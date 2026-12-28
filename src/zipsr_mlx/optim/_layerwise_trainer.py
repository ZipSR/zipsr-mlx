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
"""Opt-in experimental layerwise boundary-cache trainer (P1b).

P1a (``ZipSRAdamWMLX.make_compiled_trainer``) remains the sole default compiled trainer.
Callers must explicitly pass ``experimental_p1b=True``. Global L2 ``max_grad_norm`` and
``grad_accum > 1`` are rejected fail-closed with ``ValueError``.

Note: ``use_chunked_ce=True`` uses online-logsumexp chunked cross-entropy with pre-evaluated
``mx.arange`` scatter-add indices (avoiding slice ``.at[v0:v1].add`` spikes); BF16 rounding
difference relative to full-logit exact cross-entropy is bounded at ``<= 5.2e-3``.
"""

from __future__ import annotations

import ctypes
from collections.abc import Callable
from typing import Any

from ._emb_rowv_ops import _eval_scheduler
from ._mlx_graph import build_graph_step_ctx, dispatch_batch_entries, lookup_key_path
from ._shared import key_path_to_str

_DEFAULT_CHUNK_TOKENS = 128
_DEFAULT_VOCAB_TILE = 32768


def validate_layerwise_optin_args(
    *, experimental_p1b: bool, max_grad_norm: float | None, grad_accum: int
) -> None:
    """Enforce BG-W2-P1B-01/05 fail-closed guards for the opt-in layerwise trainer."""
    if not experimental_p1b:
        raise ValueError(
            "make_layerwise_compiled_trainer is experimental opt-in; pass experimental_p1b=True "
            "(default compiled trainer is make_compiled_trainer)."
        )
    if max_grad_norm is not None:
        raise ValueError(
            "Layerwise opt-in trainer does not support global L2 max_grad_norm; "
            "use make_compiled_trainer (P1a) for clipped training."
        )
    if isinstance(grad_accum, bool) or int(grad_accum) != 1:
        raise ValueError(
            "Layerwise opt-in trainer requires grad_accum == 1; "
            "use make_compiled_trainer (P1a) for gradient accumulation."
        )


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


def _lse_tile_step(
    mx: Any,
    h_c: Any,
    w_tile: Any,
    y_c: Any,
    row_idx: Any,
    state: tuple[Any, Any, Any],
    v_range: tuple[int, int],
) -> tuple[Any, Any, Any]:
    m, s, z_y = state
    v0, v1 = v_range
    z_tile = (h_c @ w_tile.T).astype(mx.float32)
    new_m = mx.maximum(m, mx.max(z_tile, axis=-1))
    s = s * mx.exp(m - new_m) + mx.sum(mx.exp(z_tile - new_m[:, None]), axis=-1)
    hit_val = z_tile[row_idx, mx.clip(y_c - v0, 0, (v1 - v0) - 1)]
    z_y = z_y + mx.where((y_c >= v0) & (y_c < v1), hit_val, mx.zeros(y_c.shape, mx.float32))
    mx.eval(new_m, s, z_y)
    del z_tile, hit_val
    return new_m, s, z_y


def _lse_tile_pass(mx: Any, h_c: Any, w_head: Any, y_c: Any, vocab_tile: int) -> tuple[Any, Any]:
    n_c = h_c.shape[0]
    row_idx = mx.arange(n_c, dtype=mx.int32)
    state = (
        mx.full((n_c,), -float("inf"), mx.float32),
        mx.zeros((n_c,), mx.float32),
        mx.zeros((n_c,), mx.float32),
    )
    for v0 in range(0, w_head.shape[0], vocab_tile):
        v1 = min(w_head.shape[0], v0 + vocab_tile)
        state = _lse_tile_step(mx, h_c, w_head[v0:v1], y_c, row_idx, state, (v0, v1))
    lse_c = state[0] + mx.log(state[1])
    return lse_c, mx.sum(lse_c - state[2])


def _dlogits_tile(
    mx: Any, h_c: Any, w_tile: Any, y_c: Any, lse_c: Any, v_range: tuple[int, int], inv_n: Any
) -> Any:
    p_tile = mx.exp((h_c @ w_tile.T).astype(mx.float32) - lse_c[:, None])
    mask = (mx.arange(v_range[0], v_range[1], dtype=mx.int32)[None, :] == y_c[:, None]).astype(
        mx.float32
    )
    return ((p_tile - mask) * inv_n).astype(h_c.dtype)


def _accumulate_dw_tile(
    mx: Any, dw_acc: Any, dw_tile: Any, v_range: tuple[int, int], single_shot: bool
) -> Any:
    if single_shot:
        return dw_tile
    # Pre-eval arange indices so MLX donates dw_acc without slice .at[v0:v1].add spikes.
    idx_v = mx.arange(v_range[0], v_range[1], dtype=mx.int32)
    mx.eval(idx_v)
    out = dw_acc.at[idx_v].add(dw_tile)
    mx.eval(out)
    del idx_v
    return out


def _ce_chunk_grads(
    mx: Any,
    h_c: Any,
    w_head: Any,
    y_c: Any,
    lse_c: Any,
    dw_acc: Any,
    inv_n: Any,
    opts: tuple[int, bool, bool],
) -> tuple[Any, Any]:
    vocab_tile, need_dw, single_shot = opts
    dh_c = mx.zeros(h_c.shape, dtype=mx.float32)
    for v0 in range(0, w_head.shape[0], vocab_tile):
        v1 = min(w_head.shape[0], v0 + vocab_tile)
        w_tile = w_head[v0:v1]
        dl = _dlogits_tile(mx, h_c, w_tile, y_c, lse_c, (v0, v1), inv_n)
        dh_c = dh_c + (dl @ w_tile).astype(mx.float32)
        if need_dw:
            dw_tile = (dl.T @ h_c).astype(w_head.dtype)
            mx.eval(dh_c, dw_tile)
            dw_acc = _accumulate_dw_tile(mx, dw_acc, dw_tile, (v0, v1), single_shot)
            del dw_tile
        else:
            mx.eval(dh_c)
        del dl, w_tile
    return dh_c.astype(h_c.dtype), dw_acc


def _chunked_ce_lse_and_dh(
    mx: Any, h_2d: Any, w_head: Any, targets_1d: Any, *, chunk_tokens: int, vocab_tile: int
) -> tuple[Any, Any, Any]:
    """Online-logsumexp chunked CE returning ``(loss_mean, dh_2d, lse_all)``."""
    inv_n = mx.array(1.0 / float(h_2d.shape[0]), dtype=mx.float32)
    loss_acc = mx.array(0.0, dtype=mx.float32)
    dh_lse: tuple[list[Any], list[Any]] = ([], [])
    for t0 in range(0, h_2d.shape[0], chunk_tokens):
        sl = slice(t0, min(h_2d.shape[0], t0 + chunk_tokens))
        lse_c, loss_c = _lse_tile_pass(mx, h_2d[sl], w_head, targets_1d[sl], vocab_tile)
        loss_acc = loss_acc + loss_c
        mx.eval(loss_acc, lse_c)
        dh_lse[1].append(lse_c)
        dh_lse[0].append(
            _ce_chunk_grads(
                mx, h_2d[sl], w_head, targets_1d[sl], lse_c, None, inv_n, (vocab_tile, False, False)
            )[0]
        )
    dh_2d = dh_lse[0][0] if len(dh_lse[0]) == 1 else mx.concatenate(dh_lse[0], axis=0)
    lse_all = dh_lse[1][0] if len(dh_lse[1]) == 1 else mx.concatenate(dh_lse[1], axis=0)
    mx.eval(loss_acc, dh_2d, lse_all)
    return loss_acc * inv_n, dh_2d, lse_all


def _chunked_ce_compute_dw(
    mx: Any,
    h_2d: Any,
    w_head: Any,
    targets_1d: Any,
    lse_all: Any,
    *,
    chunk_tokens: int,
    vocab_tile: int,
) -> Any:
    """Recompute ``dW_head`` over tiles using pre-evaluated ``mx.arange`` scatter-add."""
    inv_n = mx.array(1.0 / float(h_2d.shape[0]), dtype=mx.float32)
    single = h_2d.shape[0] <= chunk_tokens and w_head.shape[0] <= vocab_tile
    dw_acc: Any = None if single else mx.zeros(w_head.shape, dtype=w_head.dtype)
    if dw_acc is not None:
        mx.eval(dw_acc)
    for t0 in range(0, h_2d.shape[0], chunk_tokens):
        t1 = min(h_2d.shape[0], t0 + chunk_tokens)
        for v0 in range(0, w_head.shape[0], vocab_tile):
            v1 = min(w_head.shape[0], v0 + vocab_tile)
            dl = _dlogits_tile(
                mx, h_2d[t0:t1], w_head[v0:v1], targets_1d[t0:t1], lse_all[t0:t1], (v0, v1), inv_n
            )
            dw_tile = (dl.T @ h_2d[t0:t1]).astype(w_head.dtype)
            mx.eval(dw_tile)
            dw_acc = _accumulate_dw_tile(mx, dw_acc, dw_tile, (v0, v1), single)
            del dl, dw_tile
    return dw_acc


def _chunked_ce_loss_dh_dw(
    mx: Any, h_2d: Any, w_head: Any, targets_1d: Any, *, chunk_tokens: int, vocab_tile: int
) -> tuple[Any, Any, Any]:
    """Single-pass untied chunked CE returning ``(loss_mean, dh_2d, dW)``."""
    inv_n = mx.array(1.0 / float(h_2d.shape[0]), dtype=mx.float32)
    single = h_2d.shape[0] <= chunk_tokens and w_head.shape[0] <= vocab_tile
    dw_acc: Any = None if single else mx.zeros(w_head.shape, dtype=w_head.dtype)
    if dw_acc is not None:
        mx.eval(dw_acc)
    loss_acc = mx.array(0.0, dtype=mx.float32)
    dh_chunks: list[Any] = []
    for t0 in range(0, h_2d.shape[0], chunk_tokens):
        lse_c, loss_c = _lse_tile_pass(
            mx, h_2d[t0 : t0 + chunk_tokens], w_head, targets_1d[t0 : t0 + chunk_tokens], vocab_tile
        )
        loss_acc = loss_acc + loss_c
        mx.eval(loss_acc, lse_c)
        dh_c, dw_acc = _ce_chunk_grads(
            mx,
            h_2d[t0 : t0 + chunk_tokens],
            w_head,
            targets_1d[t0 : t0 + chunk_tokens],
            lse_c,
            dw_acc,
            inv_n,
            (vocab_tile, True, single),
        )
        dh_chunks.append(dh_c)
    dh_2d = dh_chunks[0] if len(dh_chunks) == 1 else mx.concatenate(dh_chunks, axis=0)
    mx.eval(loss_acc, dh_2d, dw_acc)
    return loss_acc * inv_n, dh_2d, dw_acc


def _make_layer_step_fns(mx: Any, compile_layers: bool) -> Any:
    cache: dict[tuple[str, ...], tuple[Any, Any]] = {}

    def _get(layer: Any, key_names: tuple[str, ...]) -> tuple[Any, Any]:
        if key_names in cache:
            return cache[key_names]
        from mlx.utils import tree_unflatten

        def _fwd(h: Any, *flat_w: Any) -> Any:
            orig = layer.trainable_parameters()
            layer.update(tree_unflatten(list(zip(key_names, flat_w, strict=True))))
            try:
                return layer(h, mask="causal", cache=None)
            finally:
                layer.update(orig)

        def _vjp_fn(h: Any, dh_out: Any, *flat_w: Any) -> tuple[Any, ...]:
            return tuple(mx.vjp(_fwd, [h, *flat_w], [dh_out])[1])

        pair = (mx.compile(_fwd), mx.compile(_vjp_fn)) if compile_layers else (_fwd, _vjp_fn)
        cache[key_names] = pair
        return pair

    return _get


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


def _prepare_step_ctx(mx: Any, opt: Any, model: Any, lr: float | None) -> Any:
    if not opt._initialized:
        opt.init(model.trainable_parameters())
        mx.eval(opt.state)
    elif not opt._tied_ready:
        opt._rebuild_tied_maps(model.trainable_parameters())
    if lr is not None:
        opt.state["learning_rate"] = mx.array(float(lr), dtype=mx.float32)
    else:
        for s_name, sched in opt._schedulers.items():
            opt.state[s_name] = _eval_scheduler(sched, opt.step, mx)
    opt.state["step"] = opt.step + mx.array(1, dtype=getattr(mx, "uint64", mx.uint32))
    ctx = build_graph_step_ctx(opt.step, opt.learning_rate, opt.config, mx)
    mx.eval(
        ctx.fparams_decay, ctx.fparams_nodecay, ctx.step_u, ctx.step_u_2,
        ctx.is_first_u32, ctx.lr_f32, ctx.inv_bc1, ctx.inv_sqrt_bc2,
        ctx.lr_wd, ctx.min_phi, *ctx.fp32_decay, *ctx.fp32_nodecay,
    )  # fmt: skip
    return ctx


def _forward_boundaries(
    mx: Any, model: Any, x_in: Any, get_layer_fns: Any, *, compile_layers: bool
) -> tuple[dict[int, Any], Any]:
    from mlx.utils import tree_flatten

    layers = model.model.layers
    h = model.model.embed_tokens(x_in)
    mx.eval(h)
    boundaries: dict[int, Any] = {0: h}
    for i, layer in enumerate(layers):
        if compile_layers:
            flat_items = tree_flatten(layer.trainable_parameters())
            h = get_layer_fns(layer, tuple(k for k, _ in flat_items))[0](
                h, *[v for _, v in flat_items]
            )
            del flat_items
        else:
            h = layer(h, mask="causal", cache=None)
        mx.eval(h)
        if i < len(layers) - 1:
            boundaries[i + 1] = h
    return boundaries, h


def _head_backward(
    mx: Any,
    nn: Any,
    model: Any,
    opt: Any,
    ctx: Any,
    h_norm_2d: Any,
    y_tgt: Any,
    cfg: dict[str, Any],
) -> tuple[Any, Any, Any, tuple[int, int]]:
    tie = cfg["tie"]
    w_head = model.model.embed_tokens.weight if tie else model.lm_head.weight
    if cfg["use_chunked_ce"] and tie:
        la, dh, car = _chunked_ce_lse_and_dh(
            mx, h_norm_2d, w_head, y_tgt, chunk_tokens=cfg["chunk_tokens"], vocab_tile=cfg["vocab_tile"]
        )  # fmt: skip
        return la, dh, car, (0, 0)
    if cfg["use_chunked_ce"]:
        la, dh, dw_lm = _chunked_ce_loss_dh_dw(
            mx, h_norm_2d, w_head, y_tgt, chunk_tokens=cfg["chunk_tokens"], vocab_tile=cfg["vocab_tile"]
        )  # fmt: skip
    else:

        def _loss_ce(hh: Any, ww: Any) -> Any:
            return nn.losses.cross_entropy((hh @ ww.T).astype(mx.float32), y_tgt, reduction="mean")

        la, (dh, dw_lm) = mx.value_and_grad(_loss_ce, argnums=(0, 1))(h_norm_2d, w_head)
        mx.eval(la, dh, dw_lm)
    if tie:
        return la, dh, dw_lm, (0, 0)
    del w_head
    don = _update_single_leaf_donated(
        mx, opt, ctx, model.lm_head, "weight", ("lm_head", "weight"), dw_lm,
        verify_donation=cfg["verify_donation"],
    )  # fmt: skip
    return la, dh, None, don


def _norm_with_w(norm_mod: Any, hh: Any, nw: Any) -> Any:
    orig_w = norm_mod.weight
    norm_mod.weight = nw
    try:
        return norm_mod(hh)
    finally:
        norm_mod.weight = orig_w


def _norm_backward_update(
    mx: Any,
    opt: Any,
    ctx: Any,
    norm_mod: Any,
    h_pre: Any,
    dh_n2: Any,
    verify_donation: bool,
) -> tuple[Any, tuple[int, int]]:
    dh_n3 = dh_n2.reshape(h_pre.shape)
    _, (dh_out, dn_w) = mx.vjp(
        lambda hh, nw: _norm_with_w(norm_mod, hh, nw), [h_pre, norm_mod.weight], [dh_n3]
    )
    mx.eval(dh_out, dn_w)
    del dh_n3
    don = _update_single_leaf_donated(
        mx, opt, ctx, norm_mod, "weight", ("model", "norm", "weight"), dn_w,
        verify_donation=verify_donation,
    )  # fmt: skip
    return dh_out, don


def _norm_and_head_step(
    mx: Any, nn: Any, model: Any, opt: Any, ctx: Any, h_pre: Any, y_tgt: Any, cfg: dict[str, Any]
) -> tuple[float, Any, Any, Any, tuple[int, int]]:
    h_n3 = model.model.norm(h_pre)
    mx.eval(h_n3)
    h_n2 = h_n3.reshape(-1, h_n3.shape[-1])
    del h_n3
    head_res = _head_backward(mx, nn, model, opt, ctx, h_n2, y_tgt, cfg)
    loss_val = float(head_res[0].item())
    dh_out, ndon = _norm_backward_update(
        mx, opt, ctx, model.model.norm, h_pre, head_res[1], cfg["verify_donation"]
    )
    return loss_val, dh_out, h_n2, head_res[2], (head_res[3][0] + ndon[0], head_res[3][1] + ndon[1])


def _emb_backward(
    mx: Any,
    model: Any,
    opt: Any,
    ctx: Any,
    xy_dh: tuple[Any, Any, Any, Any, Any],
    cfg: dict[str, Any],
) -> tuple[int, int]:
    x_in, dh_emb, h_norm_2d, y_tgt, carrier = xy_dh
    w_emb = model.model.embed_tokens.weight
    if cfg["tie"]:
        dw_tot = (
            _chunked_ce_compute_dw(
                mx,
                h_norm_2d,
                w_emb,
                y_tgt,
                carrier,
                chunk_tokens=cfg["chunk_tokens"],
                vocab_tile=cfg["vocab_tile"],
            )
            if cfg["use_chunked_ce"]
            else carrier
        )
    else:
        dw_tot = mx.zeros(w_emb.shape, dtype=w_emb.dtype)
        mx.eval(dw_tot)
    # Drop w_emb before in-place scatter-add and donated update so refcount == 1.
    del w_emb, h_norm_2d, y_tgt, carrier, xy_dh
    dw_tot = dw_tot.at[x_in.reshape(-1)].add(dh_emb.reshape(-1, dh_emb.shape[-1]))
    del x_in, dh_emb
    mx.eval(dw_tot)
    return _update_single_leaf_donated(
        mx, opt, ctx, model.model.embed_tokens, "weight",
        ("model", "embed_tokens", "weight"), dw_tot, verify_donation=cfg["verify_donation"],
    )  # fmt: skip


def _single_layer_vjp(
    mx: Any, layer: Any, h_in: Any, dh_out: Any, get_layer_fns: Any, compile_layers: bool
) -> tuple[Any, dict[str, Any]]:
    from mlx.utils import tree_flatten, tree_unflatten

    flat_items = tree_flatten(layer.trainable_parameters())
    keys = tuple(k for k, _ in flat_items)
    flat_w = [v for _, v in flat_items]
    if compile_layers:
        vjps = get_layer_fns(layer, keys)[1](h_in, dh_out, *flat_w)
    else:

        def _lfwd(hh: Any, *fw: Any) -> Any:
            orig = layer.trainable_parameters()
            layer.update(tree_unflatten(list(zip(keys, fw, strict=True))))
            try:
                return layer(hh, mask="causal", cache=None)
            finally:
                layer.update(orig)

        vjps = mx.vjp(_lfwd, [h_in, *flat_w], [dh_out])[1]
    mx.eval(*vjps)
    return vjps[0], dict(zip(keys, vjps[1:], strict=True))


def _reverse_layers_step(
    mx: Any,
    model: Any,
    opt: Any,
    ctx: Any,
    boundaries: dict[int, Any],
    dh_out: Any,
    get_layer_fns: Any,
    cfg: dict[str, Any],
) -> tuple[Any, int, int]:
    hits = total = 0
    for i in range(len(model.model.layers) - 1, -1, -1):
        layer = model.model.layers[i]
        dh_in, grads_d = _single_layer_vjp(
            mx, layer, boundaries.pop(i), dh_out, get_layer_fns, cfg["compile_layers"]
        )
        del dh_out
        hl, tl = _update_single_module_donated(
            mx, opt, ctx, layer, ("model", "layers", i), grads_d,
            verify_donation=cfg["verify_donation"], async_eval_opt=cfg["async_eval_opt"],
        )  # fmt: skip
        hits, total, dh_out = hits + hl, total + tl, dh_in
    if cfg["async_eval_opt"]:
        mx.synchronize()
    return dh_out, hits, total


def _run_layerwise_step(
    mx: Any,
    nn: Any,
    model: Any,
    opt: Any,
    tok_batch: Any,
    lr: float | None,
    get_layer_fns: Any,
    cfg: dict[str, Any],
) -> tuple[float, dict[str, Any]]:
    ctx = _prepare_step_ctx(mx, opt, model, lr)
    boundaries, h_pre = _forward_boundaries(
        mx, model, tok_batch[:, :-1], get_layer_fns, compile_layers=cfg["compile_layers"]
    )
    head = _norm_and_head_step(mx, nn, model, opt, ctx, h_pre, tok_batch[:, 1:].reshape(-1), cfg)
    del h_pre
    dh_out, hl, tl = _reverse_layers_step(
        mx, model, opt, ctx, boundaries, head[1], get_layer_fns, cfg
    )
    he, te = _emb_backward(
        mx,
        model,
        opt,
        ctx,
        (tok_batch[:, :-1], dh_out, head[2], tok_batch[:, 1:].reshape(-1), head[3]),
        cfg,
    )
    total = head[4][1] + tl + te
    return head[0], {
        "donation_hits": head[4][0] + hl + he, "donation_total": total,
        "donation_rate": ((head[4][0] + hl + he) / total) if total > 0 else 1.0,
        "experimental_p1b": True, "use_chunked_ce": cfg["use_chunked_ce"],
        "compile_layers": cfg["compile_layers"], "async_eval_opt": cfg["async_eval_opt"],
    }  # fmt: skip


def build_layerwise_compiled_trainer(
    opt: Any,
    model: Any,
    *,
    experimental_p1b: bool = False,
    tie: bool | None = None,
    use_chunked_ce: bool = True,
    compile_layers: bool = False,
    async_eval_opt: bool = False,
    max_grad_norm: float | None = None,
    grad_accum: int = 1,
    chunk_tokens: int = _DEFAULT_CHUNK_TOKENS,
    vocab_tile: int = _DEFAULT_VOCAB_TILE,
    verify_donation: bool = False,
) -> Callable[..., tuple[float, dict[str, Any]]]:
    """Build opt-in experimental P1b layerwise trainer (fail-closed guards enforced)."""
    validate_layerwise_optin_args(
        experimental_p1b=experimental_p1b, max_grad_norm=max_grad_norm, grad_accum=grad_accum
    )
    import mlx.core as mx
    import mlx.nn as nn

    cfg: dict[str, Any] = {
        "tie": (getattr(model, "lm_head", None) is None) if tie is None else bool(tie),
        "use_chunked_ce": bool(use_chunked_ce), "compile_layers": bool(compile_layers),
        "async_eval_opt": bool(async_eval_opt), "chunk_tokens": int(chunk_tokens),
        "vocab_tile": int(vocab_tile), "verify_donation": bool(verify_donation),
    }  # fmt: skip
    get_layer_fns = _make_layer_step_fns(mx, cfg["compile_layers"])
    return lambda tok_batch, *, lr=None: _run_layerwise_step(
        mx, nn, model, opt, tok_batch, lr, get_layer_fns, cfg
    )
