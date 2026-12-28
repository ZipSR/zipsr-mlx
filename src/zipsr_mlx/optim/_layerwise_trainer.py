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

from collections.abc import Callable
from typing import Any

from ._chunked_ce import (
    _chunked_ce_compute_dw,
    _chunked_ce_loss_dh_dw,
    _chunked_ce_lse_and_dh,
)
from ._emb_rowv_ops import _eval_scheduler
from ._layerwise_donate import (
    _update_single_leaf_donated,
    _update_single_module_donated,
)
from ._mlx_graph import build_graph_step_ctx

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
