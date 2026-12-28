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
"""Online-logsumexp chunked cross-entropy helpers for the opt-in layerwise trainer."""

from __future__ import annotations

from typing import Any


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
