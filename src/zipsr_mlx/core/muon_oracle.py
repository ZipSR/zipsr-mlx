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
"""Bit-exact NumPy CPU oracle for fused Muon BF16-SR writeback (strict SG-1 CWD)."""

from __future__ import annotations

import numpy as np

from .constants import bf16_u16_to_fp32_np, fp32_to_bf16_sr_u16_np, philox4x32_np


def _load_ortho_f32(o_vals: np.ndarray, *, o_is_bf16_u16: bool) -> np.ndarray:
    arr = np.asarray(o_vals)
    if o_is_bf16_u16:
        return bf16_u16_to_fp32_np(arr.astype(np.uint16).reshape(-1))
    return arr.astype(np.float32).reshape(-1)


def step_muon_bf16_sr_writeback_cpu_ref(
    p_bf16_u16: np.ndarray,
    o_vals: np.ndarray,
    *,
    decay: float,
    eff_lr: float,
    seed: int = 42,
    step: int = 1,
    n_rounds: int = 7,
    use_cwd: bool = False,
    o_is_bf16_u16: bool = False,
) -> np.ndarray:
    """Bit-exact NumPy oracle for fused Muon BF16-SR writeback with strict SG-1 CWD predicate."""
    p_arr = np.asarray(p_bf16_u16, dtype=np.uint16).reshape(-1)
    o_f32 = _load_ortho_f32(o_vals, o_is_bf16_u16=o_is_bf16_u16)
    if p_arr.size != o_f32.size or p_arr.size <= 0:
        raise ValueError(f"Shape/numel mismatch: p={p_arr.size}, o={o_f32.size}")
    p_f32 = bf16_u16_to_fp32_np(p_arr)
    with np.errstate(invalid="ignore", over="ignore"):
        eff_dec = (
            np.where((p_f32 * o_f32) > np.float32(0.0), np.float32(decay), np.float32(1.0)).astype(
                np.float32
            )
            if use_cwd
            else np.float32(decay)
        )
        upd = (
            np.float32(0.0)
            if np.float32(eff_lr) == np.float32(0.0)
            else (np.float32(eff_lr) * o_f32).astype(np.float32)
        )
        w_ideal = (p_f32 * eff_dec - upd).astype(np.float32)
    r0 = philox4x32_np(
        seed, np.arange(p_arr.size, dtype=np.int64), step_counter=step, n_rounds=n_rounds
    )[0]
    return fp32_to_bf16_sr_u16_np(w_ideal, r0 & np.uint32(0xFFFF)).reshape(p_bf16_u16.shape)


def _apply_sparse_sr_chunk(
    p_sel: np.ndarray,
    o_sel: np.ndarray,
    global_gid: np.ndarray,
    *,
    decay: float,
    eff_lr: float,
    seed: int,
    step: int,
    n_rounds: int,
    use_cwd: bool,
) -> np.ndarray:
    p_f32 = bf16_u16_to_fp32_np(p_sel)
    with np.errstate(invalid="ignore", over="ignore"):
        eff_dec = (
            np.where((p_f32 * o_sel) > np.float32(0.0), np.float32(decay), np.float32(1.0))
            if use_cwd
            else np.float32(decay)
        )
        upd = np.float32(0.0) if np.float32(eff_lr) == 0.0 else (np.float32(eff_lr) * o_sel)
        w_ideal = (p_f32 * np.float32(eff_dec) - upd).astype(np.float32)
    r0 = philox4x32_np(seed, global_gid, step_counter=step, n_rounds=n_rounds)[0]
    return fp32_to_bf16_sr_u16_np(w_ideal, r0 & np.uint32(0xFFFF))


def step_muon_sparse_tile_bf16_sr_writeback_cpu_ref(
    p_bf16_u16: np.ndarray,
    o_sub_vals: np.ndarray,
    row_lut: np.ndarray,
    col_lut: np.ndarray,
    *,
    decay: float,
    eff_lr: float,
    seed: int = 42,
    step: int = 1,
    n_rounds: int = 7,
    use_cwd: bool = False,
    o_is_bf16_u16: bool = False,
) -> np.ndarray:
    """Bit-exact NumPy CPU oracle matching Kernel 4v (global_gid Philox, 0-bit unselected)."""
    p_2d = np.asarray(p_bf16_u16, dtype=np.uint16)
    o_2d = (
        bf16_u16_to_fp32_np(np.asarray(o_sub_vals, dtype=np.uint16))
        if o_is_bf16_u16
        else np.asarray(o_sub_vals, dtype=np.float32)
    )
    out = p_2d.copy()
    r_sel = np.flatnonzero(np.asarray(row_lut, dtype=np.int32) >= 0)
    c_sel = np.flatnonzero(np.asarray(col_lut, dtype=np.int32) >= 0)
    if r_sel.size == 0 or c_sel.size == 0:
        return out
    rr, cc = np.meshgrid(r_sel, c_sel, indexing="ij")
    o_sel = o_2d[np.asarray(row_lut)[rr], np.asarray(col_lut)[cc]].reshape(-1)
    updated = _apply_sparse_sr_chunk(
        p_2d[rr, cc].reshape(-1),
        o_sel,
        (rr * p_2d.shape[1] + cc).reshape(-1).astype(np.int64),
        decay=decay,
        eff_lr=eff_lr,
        seed=seed,
        step=step,
        n_rounds=n_rounds,
        use_cwd=use_cwd,
    )
    out[rr, cc] = updated.reshape(rr.shape)
    return out
