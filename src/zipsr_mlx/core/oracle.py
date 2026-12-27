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
"""Exact NumPy/CPU reference oracles and Metal source hygiene checks."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

from .constants import (
    DYN4_LEVELS,
    F32_POW2_127,
    FP32_MAX_VAL,
    GUARDED_ABSMAX_EPS,
    INV_DSQRT_DYN4,
    MUON_NORMAL_AMAX_THRESH,
    MUON_UE8M0_NAN_INF,
    NF4_LEVELS,
    NF4_MIDPOINTS,
    SQRT_DYN4_LEVELS,
    bf16_u16_to_fp32_np,
    fp32_to_bf16_rtn_u16_np,
    fp32_to_bf16_sr_u16_np,
    pack_uint4_np,
    philox4x32_np,
    unpack_uint4_np,
)
from .emb_rowv_oracle import step_emb_rowv_bf16g_cpu_ref, step_emb_rowv_cpu_ref  # noqa: F401
from .muon_oracle import step_muon_bf16_sr_writeback_cpu_ref  # noqa: F401
from .policy import ZipSRConfig, compute_cautious_min_phi, compute_step_scalars


def _bracket_lo_15(val: np.ndarray, levels: np.ndarray) -> np.ndarray:
    gt3 = val > levels[8]
    gt2 = val > np.where(gt3, levels[12], levels[4])
    t1 = np.where(gt3, np.where(gt2, levels[14], levels[10]), np.where(gt2, levels[6], levels[2]))
    gt1 = val > t1
    t0_lo = np.where(gt2, np.where(gt1, levels[7], levels[5]), np.where(gt1, levels[3], levels[1]))
    t0_hi = np.where(
        gt2, np.where(gt1, levels[15], levels[13]), np.where(gt1, levels[11], levels[9])
    )
    gt0 = val > np.where(gt3, t0_hi, t0_lo)
    return (
        (gt3.astype(np.int64) << 3)
        | (gt2.astype(np.int64) << 2)
        | (gt1.astype(np.int64) << 1)
        | gt0.astype(np.int64)
    )


def quantize_nf4_rtn_np(x_f32: np.ndarray, inv_scale: np.ndarray) -> np.ndarray:
    """Quantize normalized values to 4-bit NF4 using round-to-nearest."""
    y = np.clip(x_f32 * inv_scale, np.float32(-1.0), np.float32(1.0))
    m = NF4_MIDPOINTS
    ge3 = y >= m[7]
    ge2 = y >= np.where(ge3, m[11], m[3])
    ge1 = y >= np.where(ge3, np.where(ge2, m[13], m[9]), np.where(ge2, m[5], m[1]))
    t0_lo = np.where(ge2, np.where(ge1, m[6], m[4]), np.where(ge1, m[2], m[0]))
    t0_hi = np.where(ge2, np.where(ge1, m[14], m[12]), np.where(ge1, m[10], m[8]))
    ge0 = y >= np.where(ge3, t0_hi, t0_lo)
    return (
        (ge3.astype(np.uint8) << 3)
        | (ge2.astype(np.uint8) << 2)
        | (ge1.astype(np.uint8) << 1)
        | ge0.astype(np.uint8)
    )


def quantize_nf4_sr_np(x_f32: np.ndarray, inv_scale: np.ndarray, u_rand: np.ndarray) -> np.ndarray:
    """Quantize normalized values to 4-bit NF4 using unbiased stochastic rounding."""
    y = np.clip(x_f32 * inv_scale, np.float32(-1.0), np.float32(1.0))
    lo = _bracket_lo_15(y, NF4_LEVELS)
    hi = lo + 1
    span = np.maximum(NF4_LEVELS[hi] - NF4_LEVELS[lo], np.float32(1e-30))
    prob_hi = np.clip((y - NF4_LEVELS[lo]) / span, np.float32(0.0), np.float32(1.0))
    return (np.where(u_rand < prob_hi, hi, lo).astype(np.uint8)) & np.uint8(0x0F)


def dyn4_sr_nodiv_np(
    v_pos: np.ndarray,
    sqrt_v_bc2: np.ndarray,
    inv_den: np.ndarray,
    v_sc: np.ndarray,
    eps: float,
    u_rand: np.ndarray,
    *,
    inv_sqrt_bc2: float,
) -> np.ndarray:
    """Division-free preconditioner-space Dyn4 stochastic rounding."""
    inv_v_sc = (np.float32(1.0) / v_sc).reshape(-1, 1)
    s_sq = (np.sqrt(v_sc) * np.float32(inv_sqrt_bc2)).reshape(-1, 1)
    inv_s_sq = (np.float32(1.0) / np.maximum(s_sq, np.float32(1e-30))).astype(np.float32)
    v_bar = np.clip(v_pos * inv_v_sc, np.float32(0.0), np.float32(1.0))
    lo = _bracket_lo_15(v_bar, DYN4_LEVELS)
    hi = lo + 1
    return _dyn4_sample(
        v_pos, v_bar, v_sc, lo, hi, sqrt_v_bc2, inv_den, s_sq, inv_s_sq, eps, u_rand
    )


def _dyn4_sample(
    v_pos: np.ndarray,
    v_bar: np.ndarray,
    v_sc: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    sqrt_v_bc2: np.ndarray,
    inv_den: np.ndarray,
    s_sq: np.ndarray,
    inv_s_sq: np.ndarray,
    eps: float,
    u_rand: np.ndarray,
) -> np.ndarray:
    eps_f = np.float32(eps)
    d_l = SQRT_DYN4_LEVELS[lo] * s_sq + eps_f
    d_r = SQRT_DYN4_LEVELS[hi] * s_sq + eps_f
    diff_r = SQRT_DYN4_LEVELS[hi] * s_sq - sqrt_v_bc2
    prob_raw = (inv_den * d_l) * (diff_r * INV_DSQRT_DYN4[lo]) * inv_s_sq
    valid = (s_sq > np.float32(1e-30)) & (d_r > d_l)
    prob_l = np.where(valid, np.clip(prob_raw, np.float32(0.0), np.float32(1.0)), np.float32(1.0))
    v_sc_col = v_sc.reshape(-1, 1)
    at_lo = (v_bar <= DYN4_LEVELS[lo]) | (
        (v_sc_col > np.float32(0.0)) & (v_pos <= DYN4_LEVELS[lo] * v_sc_col)
    )
    at_hi = (v_bar >= DYN4_LEVELS[hi]) | (
        (v_sc_col > np.float32(0.0)) & (v_pos >= DYN4_LEVELS[hi] * v_sc_col)
    )
    prob_l = np.where(at_hi, np.float32(0.0), np.where(valid & at_lo, np.float32(1.0), prob_l))
    return (np.where(u_rand.astype(np.float32) < prob_l, lo, hi).astype(np.uint8)) & np.uint8(0x0F)


def _dequant_adamw_prev(
    numel: int,
    step: int,
    mq_packed: np.ndarray,
    ms: np.ndarray,
    vq_packed: np.ndarray,
    vs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if step == 1:
        return np.zeros(numel, dtype=np.float32), np.zeros(numel, dtype=np.float32)
    n_blk = numel // 128
    m_prev = (
        NF4_LEVELS[unpack_uint4_np(mq_packed).reshape(n_blk, 128)] * ms.reshape(n_blk, 1)
    ).reshape(-1)
    v_prev = (
        DYN4_LEVELS[unpack_uint4_np(vq_packed).reshape(n_blk, 128)] * vs.reshape(n_blk, 1)
    ).reshape(-1)
    return m_prev, v_prev


def _apply_cautious_mask(
    m_new: np.ndarray, g_flat: np.ndarray, upd: np.ndarray, cautious_min_phi: float
) -> np.ndarray:
    n_blk = m_new.size // 128
    aligned = (m_new * g_flat) > np.float32(0.0)
    phi = np.maximum(
        aligned.reshape(n_blk, 128).mean(axis=1, keepdims=True).astype(np.float32),
        np.float32(cautious_min_phi),
    )
    return np.where(aligned, (upd.reshape(n_blk, 128) / phi).reshape(-1), np.float32(0.0))


def _quantize_nf4_choice(
    m_2d: np.ndarray,
    inv_m_sc: np.ndarray,
    r3: np.ndarray,
    m_nf4_sr: bool,
) -> np.ndarray:
    if not m_nf4_sr:
        return quantize_nf4_rtn_np(m_2d, inv_m_sc)
    um = np.stack((r3 & np.uint32(0xFFFF), (r3 >> np.uint32(16)) & np.uint32(0xFFFF)), axis=1)
    u_f = um.reshape(m_2d.shape).astype(np.float32) * np.float32(1.52587890625e-05)
    return quantize_nf4_sr_np(m_2d, inv_m_sc, u_f)


def _quantize_adamw_moments(
    m_new: np.ndarray,
    v_pos: np.ndarray,
    sqrt_v_bc2: np.ndarray,
    inv_den: np.ndarray,
    rand_words: tuple[np.ndarray, np.ndarray, np.ndarray],
    sc: Any,
    m_nf4_sr: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    shape = (m_new.size // 128, 128)
    m_2d, v_2d = m_new.reshape(shape), v_pos.reshape(shape)
    m_sc = np.clip(np.max(np.abs(m_2d), axis=1), GUARDED_ABSMAX_EPS, FP32_MAX_VAL).astype(
        np.float32
    )
    v_sc = np.clip(np.max(v_2d, axis=1), GUARDED_ABSMAX_EPS, FP32_MAX_VAL).astype(np.float32)
    qm = _quantize_nf4_choice(
        m_2d, (np.float32(1.0) / m_sc).reshape(-1, 1), rand_words[2], m_nf4_sr
    )
    uv = np.stack(
        (
            (rand_words[0] >> np.uint32(8)) & np.uint32(0xFFFFFF),
            (rand_words[1] >> np.uint32(8)) & np.uint32(0xFFFFFF),
        ),
        axis=1,
    ).reshape(shape).astype(np.float32) * np.float32(5.960464477539063e-08)
    qv = dyn4_sr_nodiv_np(
        v_2d,
        sqrt_v_bc2.reshape(shape),
        inv_den.reshape(shape),
        v_sc,
        sc.eps,
        uv,
        inv_sqrt_bc2=sc.inv_sqrt_bc2,
    )
    return pack_uint4_np(qm), m_sc, pack_uint4_np(qv), v_sc


def _adamw_update_vec(
    w_flat: np.ndarray,
    g_flat: np.ndarray,
    prev: tuple[np.ndarray, np.ndarray],
    sc: Any,
    use_cautious: bool,
    cautious_min_phi: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    m_new = (np.float32(sc.beta1) * prev[0] + np.float32(sc.one_m_beta1) * g_flat).astype(
        np.float32
    )
    v_pos = np.maximum(
        (np.float32(sc.beta2) * prev[1] + np.float32(sc.one_m_beta2) * (g_flat * g_flat)).astype(
            np.float32
        ),
        np.float32(0.0),
    )
    sqrt_v_bc2 = (np.sqrt(v_pos) * np.float32(sc.inv_sqrt_bc2)).astype(np.float32)
    inv_den = (np.float32(1.0) / (sqrt_v_bc2 + np.float32(sc.eps))).astype(np.float32)
    upd = ((m_new * np.float32(sc.inv_bc1)) * inv_den).astype(np.float32)
    if use_cautious:
        upd = _apply_cautious_mask(m_new, g_flat, upd, cautious_min_phi)
    w_dec = (w_flat - np.float32(sc.lr_wd_host) * w_flat).astype(np.float32)
    w_ideal = (w_dec - np.float32(sc.lr) * upd).astype(np.float32) if sc.lr != 0.0 else w_dec
    return w_ideal, m_new, v_pos, sqrt_v_bc2, inv_den


def step_adamw_cpu_ref(
    p_bf16_u16: np.ndarray,
    g_f32: np.ndarray,
    m_q_packed: np.ndarray,
    m_scale: np.ndarray,
    v_q_packed: np.ndarray,
    v_scale: np.ndarray,
    *,
    step: int = 1,
    cfg: ZipSRConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bit-exact NumPy CPU reference for one block-128 NF4/Dyn4 ZipSR-AdamW step."""
    c = ZipSRConfig(learning_rate=1e-3, weight_decay=0.0, seed=20261226) if cfg is None else cfg
    sc = compute_step_scalars(c, step)
    w_flat = bf16_u16_to_fp32_np(p_bf16_u16.reshape(-1))
    if w_flat.size <= 0 or (w_flat.size % 128) != 0:
        raise ValueError(
            f"step_adamw_cpu_ref requires positive numel % 128 == 0, got {w_flat.size}"
        )
    g_flat = np.asarray(g_f32, dtype=np.float32).reshape(-1)
    prev = _dequant_adamw_prev(w_flat.size, step, m_q_packed, m_scale, v_q_packed, v_scale)
    min_phi = compute_cautious_min_phi(c.cautious_max_scale, c.block_size)
    res = _adamw_update_vec(w_flat, g_flat, prev, sc, c.use_cautious, min_phi)
    r = philox4x32_np(
        c.seed, np.arange(w_flat.size // 2, dtype=np.int64), step_counter=step, n_rounds=c.n_rounds
    )
    r16 = np.stack(
        (r[0] & np.uint32(0xFFFF), (r[0] >> np.uint32(16)) & np.uint32(0xFFFF)), axis=1
    ).reshape(-1)
    p_out = fp32_to_bf16_sr_u16_np(res[0], r16).reshape(p_bf16_u16.shape)
    return (
        p_out,
        *_quantize_adamw_moments(
            res[1], res[2], res[3], res[4], (r[1], r[2], r[3]), sc, c.m_nf4_sr
        ),
    )


def step_adamw_bf16g_cpu_ref(
    p_bf16_u16: np.ndarray,
    g_bf16_u16: np.ndarray,
    m_q_packed: np.ndarray,
    m_scale: np.ndarray,
    v_q_packed: np.ndarray,
    v_scale: np.ndarray,
    *,
    step: int = 1,
    cfg: ZipSRConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bit-exact NumPy CPU reference for one ZipSR-AdamW step with native BF16 gradients."""
    g_f32 = bf16_u16_to_fp32_np(np.asarray(g_bf16_u16, dtype=np.uint16).reshape(-1))
    return step_adamw_cpu_ref(
        p_bf16_u16, g_f32, m_q_packed, m_scale, v_q_packed, v_scale, step=step, cfg=cfg
    )


def _round_ties_even_i8(scaled: np.ndarray) -> np.ndarray:
    f_val = np.floor(scaled)
    diff = scaled - f_val
    is_odd = (f_val.astype(np.int32) & 1) != 0
    r_val = np.where((diff > 0.5) | ((diff == 0.5) & is_odd), f_val + 1.0, f_val)
    return np.clip(r_val, -127.0, 127.0).astype(np.int8)


def _pad_to_blocks(mat: np.ndarray, block_size: int) -> tuple[np.ndarray, int]:
    cols = mat.shape[1]
    n_blk = (cols + block_size - 1) // block_size
    pad = n_blk * block_size - cols
    if not pad:
        return mat.reshape(mat.shape[0], n_blk, block_size), n_blk
    mask = (np.arange(n_blk * block_size) < cols).astype(np.float32)[None, :]
    return (np.pad(mat, ((0, 0), (0, pad))) * mask).reshape(mat.shape[0], n_blk, block_size), n_blk


def _muon_ue8m0_scales(
    m_blk: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    is_nonfinite = np.any(~np.isfinite(m_blk), axis=-1)
    amax = np.max(np.where(np.isfinite(m_blk), np.abs(m_blk), np.float32(0.0)), axis=-1).astype(
        np.float32
    )
    is_zero = (~is_nonfinite) & (amax == np.float32(0.0))
    is_sub = (~is_nonfinite) & (~is_zero) & (amax <= MUON_NORMAL_AMAX_THRESH)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        exp_n = np.clip(
            np.ceil(np.log2(np.maximum(amax, MUON_NORMAL_AMAX_THRESH) * np.float32(256.0 / 127.0)))
            + np.float32(119.0),
            0.0,
            254.0,
        ).astype(np.uint8)
    exp_u8 = np.where(
        is_nonfinite,
        MUON_UE8M0_NAN_INF,
        np.where(is_zero, np.uint8(127), np.where(is_sub, 0, exp_n)),
    ).astype(np.uint8)
    safe_exp = np.where(is_nonfinite | is_zero | (exp_u8 == 0), 0, exp_u8.astype(np.int32) - 127)
    s_eff = np.where(
        is_nonfinite | is_zero | (exp_u8 == 0),
        np.float32(1.0),
        np.ldexp(np.ones_like(amax), safe_exp),
    ).astype(np.float32)
    return is_nonfinite, exp_u8, s_eff


def _quantize_muon_blocks(
    m_new: np.ndarray, cols: int, block_size: int
) -> tuple[np.ndarray, np.ndarray]:
    m_blk, n_blk = _pad_to_blocks(m_new, block_size)
    is_nonfinite, exp_u8, s_eff = _muon_ue8m0_scales(m_blk)
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = np.where(
            is_nonfinite[:, :, None],
            np.float32(0.0),
            np.clip(
                np.where(
                    (exp_u8 == 0)[:, :, None], m_blk * F32_POW2_127, m_blk / s_eff[:, :, None]
                ),
                np.float32(-127.0),
                np.float32(127.0),
            ),
        )
    return _round_ties_even_i8(scaled).reshape(m_new.shape[0], n_blk * block_size)[:, :cols], exp_u8


def _dequant_muon_prev(
    rows: int,
    cols: int,
    m_q_prev: np.ndarray,
    m_scale_prev_u8: np.ndarray,
    is_first: bool,
    block_size: int,
) -> np.ndarray:
    if is_first:
        return np.zeros((rows, cols), dtype=np.float32)
    mq_blk, n_blk = _pad_to_blocks(m_q_prev.astype(np.float32), block_size)
    is_nan_blk = m_scale_prev_u8 == MUON_UE8M0_NAN_INF
    s_prev = np.where(
        is_nan_blk,
        np.float32(np.nan),
        np.ldexp(
            np.ones_like(m_scale_prev_u8, dtype=np.float32), m_scale_prev_u8.astype(np.int32) - 127
        ),
    )
    return (mq_blk * s_prev[:, :, None]).reshape(rows, n_blk * block_size)[:, :cols]


def step_muon_int8_cpu_ref(
    g_f32: np.ndarray,
    m_q_prev: np.ndarray,
    m_scale_prev_u8: np.ndarray,
    *,
    beta: float = 0.95,
    is_first: bool = True,
    nesterov: bool = True,
    block_size: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bit-exact NumPy CPU reference for block-128 symmetric INT8-RTN + UE8M0 Muon momentum."""
    g = np.asarray(g_f32, dtype=np.float32)
    if g.ndim != 2 or g.shape[0] <= 0 or g.shape[1] <= 0:
        raise ValueError(f"step_muon_int8_cpu_ref requires 2D non-empty array, got {g.shape}")
    m_prev = _dequant_muon_prev(
        g.shape[0], g.shape[1], m_q_prev, m_scale_prev_u8, is_first, block_size
    )
    b, one_m_b = np.float32(beta), np.float32(1.0 - float(beta))
    m_new = (b * m_prev + one_m_b * g).astype(np.float32)
    q_new, exp_u8 = _quantize_muon_blocks(m_new, g.shape[1], block_size)
    return q_new, exp_u8, fp32_to_bf16_rtn_u16_np((one_m_b * g + b * m_new) if nesterov else m_new)


def check_metal_source(metal_path: Path) -> dict[str, Any]:
    """Statically verify zero invalid [01]f literals, FTZ bit fix, and 0-bit LUT equality."""
    src = metal_path.read_text(encoding="utf-8")
    code_only = "\n".join(re.sub(r"//.*$", "", ln) for ln in src.splitlines())
    bad_lits = re.findall(r"(?<![.\w])[01]f\b", code_only)
    if bad_lits:
        raise ValueError(f"Invalid Metal float literals found: {bad_lits}")
    if not (
        "s_abs_u" in src
        and "s_flags_u" in src
        and "0x00800000u" in src
        and "exp2(-22.0f)" in src
        and "7.464389127721526e-37f" in src
    ):
        raise ValueError("Missing FTZ-immune integer-bit or normal-threshold fix in Kernel 2")
    expected_luts = {
        "NF4_LEVELS": NF4_LEVELS,
        "NF4_MIDPOINTS": NF4_MIDPOINTS,
        "DYN4_LEVELS": DYN4_LEVELS,
        "SQRT_DYN4_LEVELS": SQRT_DYN4_LEVELS,
        "INV_DSQRT_DYN4": INV_DSQRT_DYN4,
    }
    checked = {name: _verify_metal_lut(src, name, ref) for name, ref in expected_luts.items()}
    return {
        "ok": True,
        "luts_0bit_exact": checked,
        "invalid_0f_1f_literals": 0,
        "ftz_fix_present": True,
    }


def _verify_metal_lut(src: str, name: str, ref_arr: np.ndarray) -> int:
    m = re.search(rf"constant\s+float\s+{name}\[\d+\]\s*=\s*\{{([^}}]+)\}};", src, re.S)
    if m is None:
        raise ValueError(f"Missing Metal LUT constant {name}")
    toks = [t.strip() for t in m.group(1).split(",") if t.strip()]
    vals = np.array([float(t[:-1] if t.endswith("f") else t) for t in toks], dtype=np.float32)
    if vals.shape != ref_arr.shape or not np.array_equal(
        vals.view(np.uint32), ref_arr.view(np.uint32)
    ):
        raise ValueError(f"0-bit IEEE-754 LUT mismatch for {name}")
    return int(vals.size)
