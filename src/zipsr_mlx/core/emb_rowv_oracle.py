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
"""Bit-exact NumPy CPU oracle for Mode A dense emb_rowv (row-FP32 v + block-128 INT8 m)."""

from __future__ import annotations

import numpy as np

from .constants import bf16_u16_to_fp32_np, fp32_to_bf16_sr_u16_np, philox4x32_np
from .policy import EMB_ROWV_BLOCK_C, ZipSRConfig, compute_step_scalars

_M_SCALE_FLOOR = np.float32(1e-35)
_INV_127 = np.float32(1.0 / 127.0)


def _validate_emb_rowv_arrays(
    p_bf16_u16: np.ndarray,
    g_f32: np.ndarray,
    v_row: np.ndarray,
    m_q_i8: np.ndarray,
    m_scale_i8: np.ndarray,
) -> tuple[int, int, int]:
    if p_bf16_u16.ndim != 2 or p_bf16_u16.shape[0] <= 0 or p_bf16_u16.shape[1] <= 0:
        raise ValueError(f"p_bf16_u16 must be non-empty 2D [V, D], got {p_bf16_u16.shape}")
    rows, cols = int(p_bf16_u16.shape[0]), int(p_bf16_u16.shape[1])
    n_blk = (cols + EMB_ROWV_BLOCK_C - 1) // EMB_ROWV_BLOCK_C
    if g_f32.shape != (rows, cols):
        raise ValueError(f"g_f32 shape {g_f32.shape} != {(rows, cols)}")
    if v_row.shape != (rows,):
        raise ValueError(f"v_row shape {v_row.shape} != {(rows,)}")
    if m_q_i8.shape != (rows, cols):
        raise ValueError(f"m_q_i8 shape {m_q_i8.shape} != {(rows, cols)}")
    if m_scale_i8.shape != (rows, n_blk):
        raise ValueError(f"m_scale_i8 shape {m_scale_i8.shape} != {(rows, n_blk)}")
    return rows, cols, n_blk


def _detect_cold_rows(
    g2d: np.ndarray,
    sum_g2: np.ndarray,
    v_prev: np.ndarray,
    m_sc_prev: np.ndarray,
    *,
    is_first: bool,
    lr_wd: float,
    eps: float,
) -> np.ndarray:
    row_nz_g = ((g2d.view(np.uint32) & np.uint32(0x7FFFFFFF)) != np.uint32(0)).any(axis=1)
    ms_zero = (
        np.ones(g2d.shape[0], dtype=bool)
        if is_first
        else (m_sc_prev == np.float32(0.0)).all(axis=1)
    )
    return (
        (~row_nz_g)
        & (sum_g2 == np.float32(0.0))
        & (np.float32(lr_wd) == np.float32(0.0))
        & (v_prev == np.float32(0.0))
        & (np.float32(eps) > np.float32(0.0))
        & ms_zero
    )


def _dequant_m_prev(
    m_q_i8: np.ndarray,
    m_sc_prev: np.ndarray,
    cols: int,
    n_blk: int,
    is_first: bool,
) -> np.ndarray:
    rows = int(m_q_i8.shape[0])
    if is_first:
        return np.zeros((rows, cols), dtype=np.float32)
    pad = n_blk * EMB_ROWV_BLOCK_C - cols
    mq_f = m_q_i8.astype(np.float32)
    if pad:
        mq_f = np.pad(mq_f, ((0, 0), (0, pad)))
    m_blk = mq_f.reshape(rows, n_blk, EMB_ROWV_BLOCK_C) * m_sc_prev[:, :, None]
    return m_blk.reshape(rows, n_blk * EMB_ROWV_BLOCK_C)[:, :cols].astype(np.float32)


def _block_scales(m_blk: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    has_nan = np.isnan(m_blk).any(axis=-1)
    safe_abs = np.where(np.isnan(m_blk), np.float32(0.0), np.abs(m_blk))
    amax = np.where(has_nan, np.float32(np.nan), safe_abs.max(axis=-1)).astype(np.float32)
    is_zero = amax == np.float32(0.0)
    with np.errstate(invalid="ignore", over="ignore"):
        s_raw = np.maximum(amax * _INV_127, _M_SCALE_FLOOR).astype(np.float32)
        s_new = np.where(is_zero, np.float32(0.0), np.where(has_nan, np.float32(np.nan), s_raw))
    return (
        is_zero,
        s_new.astype(np.float32),
        np.where(is_zero, np.float32(1.0), s_new).astype(np.float32),
    )


def _quant_m_int8_blocks(m_new: np.ndarray, cols: int, n_blk: int) -> tuple[np.ndarray, np.ndarray]:
    rows = int(m_new.shape[0])
    pad = n_blk * EMB_ROWV_BLOCK_C - cols
    m_blk = (np.pad(m_new, ((0, 0), (0, pad))) if pad else m_new).reshape(
        rows, n_blk, EMB_ROWV_BLOCK_C
    )
    is_zero, s_new, s_div = _block_scales(m_blk)
    with np.errstate(invalid="ignore", over="ignore"):
        sc = np.clip(m_blk / s_div[:, :, None], np.float32(-127.0), np.float32(127.0))
        q_f = np.where(
            sc >= np.float32(0.0), np.floor(sc + np.float32(0.5)), np.ceil(sc - np.float32(0.5))
        )
        sc_nan = np.isnan(sc) | is_zero[:, :, None]
        q_i8 = np.where(
            sc_nan, np.int8(0), np.where(sc_nan, 0.0, q_f).astype(np.int32).astype(np.int8)
        )
    return q_i8.reshape(rows, n_blk * EMB_ROWV_BLOCK_C)[:, :cols], s_new


def _philox_bf16_sr_emb(
    w_ideal: np.ndarray, rows: int, cols: int, seed: int, step: int, n_rounds: int
) -> np.ndarray:
    pairs_per_row = (cols + 1) // 2
    row_ids = np.arange(rows, dtype=np.int64)[:, None]
    pair_c = np.arange(pairs_per_row, dtype=np.int64)[None, :]
    r0 = philox4x32_np(
        seed, row_ids * pairs_per_row + pair_c, step_counter=step, n_rounds=n_rounds
    )[0]
    r16 = np.stack((r0 & np.uint32(0xFFFF), (r0 >> np.uint32(16)) & np.uint32(0xFFFF)), axis=-1)
    return fp32_to_bf16_sr_u16_np(w_ideal, r16.reshape(rows, -1)[:, :cols])


def _emb_rowv_math(
    p_u16: np.ndarray,
    g2d: np.ndarray,
    v_prev: np.ndarray,
    m_prev: np.ndarray,
    sc: object,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        sum_g2 = (g2d * g2d).sum(axis=1, dtype=np.float32)
        v_new = (
            np.float32(sc.beta2) * v_prev  # type: ignore[attr-defined]
            + np.float32(sc.one_m_beta2) * (sum_g2 * np.float32(1.0 / float(g2d.shape[1])))  # type: ignore[attr-defined]
        ).astype(np.float32)
        v_pos = np.where(np.isnan(v_new), np.float32(np.nan), np.maximum(v_new, np.float32(0.0)))
        inv_den = (
            np.float32(1.0) / (np.sqrt(v_pos) * np.float32(sc.inv_sqrt_bc2) + np.float32(sc.eps))  # type: ignore[attr-defined]
        ).astype(np.float32)
        m_new = (np.float32(sc.beta1) * m_prev + np.float32(sc.one_m_beta1) * g2d).astype(
            np.float32
        )  # type: ignore[attr-defined]
        w_f32 = bf16_u16_to_fp32_np(p_u16)
        w_dec = (w_f32 - np.float32(sc.lr_wd_host) * w_f32).astype(np.float32)  # type: ignore[attr-defined]
        upd = ((m_new * np.float32(sc.inv_bc1)) * inv_den[:, None]).astype(np.float32)  # type: ignore[attr-defined]
        w_ideal = (
            (w_dec - np.float32(sc.lr) * upd).astype(np.float32) if sc.lr != 0.0 else w_dec  # type: ignore[attr-defined]
        )
    return sum_g2, v_new, m_new, w_ideal


def _emb_rowv_exec(
    arrs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    step: int,
    cfg: ZipSRConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dims = _validate_emb_rowv_arrays(*arrs)
    sc, is_first = compute_step_scalars(cfg, step), int(step) == 1
    v_prev = np.zeros(dims[0], dtype=np.float32) if is_first else arrs[2]
    res = _emb_rowv_math(
        arrs[0], arrs[1], v_prev, _dequant_m_prev(arrs[3], arrs[4], dims[1], dims[2], is_first), sc
    )
    p_upd = _philox_bf16_sr_emb(res[3], dims[0], dims[1], cfg.seed, step, cfg.n_rounds)
    q_upd, s_upd = _quant_m_int8_blocks(res[2], dims[1], dims[2])
    cold = _detect_cold_rows(
        arrs[1], res[0], v_prev, arrs[4], is_first=is_first, lr_wd=sc.lr_wd_host, eps=sc.eps
    )
    return (
        np.where(cold[:, None], arrs[0], p_upd),
        np.where(cold, np.float32(0.0), res[1]).astype(np.float32),
        np.where(cold[:, None], arrs[3], q_upd),
        np.where(cold[:, None], arrs[4], s_upd).astype(np.float32),
    )


def step_emb_rowv_cpu_ref(
    p_bf16_u16: np.ndarray,
    g_f32: np.ndarray,
    v_row: np.ndarray,
    m_q_i8: np.ndarray,
    m_scale_i8: np.ndarray,
    *,
    step: int = 1,
    cfg: ZipSRConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bit-exact NumPy CPU oracle for Mode A dense emb_rowv with cold-row preservation."""
    c = ZipSRConfig(learning_rate=1e-3, weight_decay=0.0, seed=42) if cfg is None else cfg
    arrs = (
        np.ascontiguousarray(p_bf16_u16, dtype=np.uint16),
        np.ascontiguousarray(g_f32, dtype=np.float32),
        np.ascontiguousarray(v_row, dtype=np.float32),
        np.ascontiguousarray(m_q_i8, dtype=np.int8),
        np.ascontiguousarray(m_scale_i8, dtype=np.float32),
    )
    return _emb_rowv_exec(arrs, step, c)


def step_emb_rowv_bf16g_cpu_ref(
    p_bf16_u16: np.ndarray,
    g_bf16_u16: np.ndarray,
    v_row: np.ndarray,
    m_q_i8: np.ndarray,
    m_scale_i8: np.ndarray,
    *,
    step: int = 1,
    cfg: ZipSRConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bit-exact NumPy CPU oracle for Mode A dense emb_rowv with native BF16 gradients."""
    g_f32 = bf16_u16_to_fp32_np(np.asarray(g_bf16_u16, dtype=np.uint16))
    return step_emb_rowv_cpu_ref(p_bf16_u16, g_f32, v_row, m_q_i8, m_scale_i8, step=step, cfg=cfg)
