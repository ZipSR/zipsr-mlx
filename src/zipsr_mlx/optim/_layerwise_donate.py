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
"""Pointer-donation audit and single-module/leaf update helpers for the layerwise trainer."""

from __future__ import annotations

import ctypes
from typing import Any

from ._mlx_graph import dispatch_batch_entries, lookup_key_path
from ._shared import key_path_to_str


def _buf_ptr(mx: Any, arr: Any) -> int:
    v = arr.view(mx.uint16) if arr.dtype == mx.bfloat16 else arr
    mv = memoryview(v)
    ptr = ctypes.addressof(ctypes.c_char.from_buffer(mv))
    mv.release()
    del mv, v
    return ptr


def _slot_keys(meta: dict[str, Any]) -> tuple[str, ...]:
    return (
        ("v_row", "m_q_i8", "m_scale_i8")
        if meta.get("is_emb_rowv")
        else (() if meta["is_island"] else ("mq", "ms", "vq", "vs"))
    )


def _capture_slot_ptrs(
    mx: Any, param: Any, st: dict[str, Any], meta: dict[str, Any]
) -> dict[str, int]:
    return {"p": _buf_ptr(mx, param), **{k: _buf_ptr(mx, st[k]) for k in _slot_keys(meta)}}


def _verify_slot_ptrs(
    mx: Any, before: dict[str, int], param: Any, st: dict[str, Any], meta: dict[str, Any]
) -> tuple[int, int]:
    keys = _slot_keys(meta)
    return int(_buf_ptr(mx, param) == before["p"]) + sum(
        int(_buf_ptr(mx, st[k]) == before[k]) for k in keys
    ), 1 + len(keys)


def _collect_state_refs(st: dict[str, Any], meta: dict[str, Any]) -> list[Any]:
    return [st[k] for k in (("w32", "m32", "v32") if meta["is_island"] else _slot_keys(meta))]


def _dispatch_module_leaf(
    mx: Any,
    opt: Any,
    ctx: Any,
    item: tuple[tuple[str | int, ...], Any, Any],
    verify_donation: bool,
    bufs: tuple[list[Any], dict[Any, Any], dict[Any, dict[str, int]], list[Any]],
) -> None:
    kp, g, p = item
    batch_entries, updated, before_ptrs, eval_refs = bufs
    canon = opt._alias_to_canonical.get(kp, kp)
    st = lookup_key_path(opt._state, canon)
    meta = opt._leaf_meta[canon]
    if verify_donation:
        before_ptrs[canon] = _capture_slot_ptrs(mx, p, st, meta)
    if (
        opt._use_batch_primitive
        and opt._ext is not None
        and not meta["is_island"]
        and not meta.get("is_emb_rowv")
    ):
        batch_entries.append((canon, g, p, st, meta))
    else:
        updated[canon] = opt._apply_leaf_with_meta(key_path_to_str(canon), g, p, st, meta, ctx)
        eval_refs.extend(_collect_state_refs(st, meta))


def _flush_module_updates(
    mx: Any,
    opt: Any,
    ctx: Any,
    module: Any,
    prefix: tuple[str | int, ...],
    bufs: tuple[list[Any], dict[Any, Any], dict[Any, dict[str, int]], list[Any]],
    *,
    async_eval_opt: bool,
) -> None:
    from mlx.utils import tree_unflatten

    if bufs[0]:
        bufs[1].update(dispatch_batch_entries(opt._ext, bufs[0], opt, ctx))
        bufs[3].extend(r for entry in bufs[0] for r in _collect_state_refs(entry[3], entry[4]))
        bufs[0].clear()
    rel_updates = [(".".join(str(s) for s in c[len(prefix) :]), v) for c, v in bufs[1].items()]
    bufs[1].clear()
    module.update(tree_unflatten(rel_updates))
    (mx.async_eval if async_eval_opt else mx.eval)(*[v for _, v in rel_updates], *bufs[3])
    bufs[3].clear()


def _tally_module_donation(
    mx: Any,
    opt: Any,
    module: Any,
    prefix: tuple[str | int, ...],
    before_ptrs: dict[Any, dict[str, int]],
) -> tuple[int, int]:
    from mlx.utils import tree_flatten

    hits = total = 0
    cur_params = dict(tree_flatten(module.trainable_parameters()))
    for canon, bptrs in before_ptrs.items():
        meta = opt._leaf_meta[canon]
        if meta["is_island"]:
            continue
        rel_k = ".".join(str(s) for s in canon[len(prefix) :])
        h, t = _verify_slot_ptrs(
            mx, bptrs, cur_params[rel_k], lookup_key_path(opt._state, canon), meta
        )
        hits, total = hits + h, total + t
    return hits, total


def _update_single_module_donated(
    mx: Any,
    opt: Any,
    ctx: Any,
    module: Any,
    prefix: tuple[str | int, ...],
    grads_dict: dict[str, Any],
    *,
    verify_donation: bool,
    async_eval_opt: bool,
) -> tuple[int, int]:
    from mlx.utils import tree_flatten

    params_flat = dict(tree_flatten(module.trainable_parameters()))
    bufs: tuple[list[Any], dict[Any, Any], dict[Any, dict[str, int]], list[Any]] = ([], {}, {}, [])
    for rel_key in list(params_flat.keys()):
        g = grads_dict.pop(rel_key, None)
        if g is None:
            continue
        kp = (*prefix, *tuple(int(s) if s.isdigit() else s for s in rel_key.split(".")))
        _dispatch_module_leaf(
            mx, opt, ctx, (kp, g, params_flat.pop(rel_key)), verify_donation, bufs
        )
    del params_flat
    _flush_module_updates(mx, opt, ctx, module, prefix, bufs, async_eval_opt=async_eval_opt)
    return _tally_module_donation(mx, opt, module, prefix, bufs[2]) if verify_donation else (0, 0)


def _update_single_leaf_donated(
    mx: Any,
    opt: Any,
    ctx: Any,
    owner: Any,
    attr: str,
    kp: tuple[str | int, ...],
    grad: Any,
    *,
    verify_donation: bool,
) -> tuple[int, int]:
    canon = opt._alias_to_canonical.get(kp, kp)
    st = lookup_key_path(opt._state, canon)
    meta = opt._leaf_meta[canon]
    p = getattr(owner, attr)
    before = _capture_slot_ptrs(mx, p, st, meta) if verify_donation else {}
    new_p = opt._apply_leaf_with_meta(key_path_to_str(canon), grad, p, st, meta, ctx)
    del grad, p
    setattr(owner, attr, new_p)
    state_refs = _collect_state_refs(st, meta)
    mx.eval(new_p, *state_refs)
    del new_p, state_refs
    if verify_donation and not meta["is_island"]:
        return _verify_slot_ptrs(mx, before, getattr(owner, attr), st, meta)
    return 0, 0
