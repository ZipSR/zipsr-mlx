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
"""Shared IEEE-754 constants, NF4/Dyn4 LUTs, Philox-4x32-7, and BF16 conversion helpers."""

from __future__ import annotations

import hashlib
import math

import numpy as np

PHILOX_M0 = 0xD2511F53
PHILOX_M1 = 0xCD9E8D57
PHILOX_W0 = 0x9E3779B9
PHILOX_W1 = 0xBB67AE85
U32_MASK = 0xFFFFFFFF

F32_MIN_NORMAL = np.float32(1.1754943508222875e-38)
E8M0_MIN_SCALE = np.float32(5.877471754111438e-39)
MUON_NORMAL_AMAX_THRESH = np.float32(7.464389127721526e-37)
MUON_UE8M0_NAN_INF = np.uint8(255)
F32_POW2_127 = np.float32(1.7014118346046923e38)
GUARDED_ABSMAX_EPS = np.float32(1e-12)
FP32_MAX_VAL = np.float32(3.4028234663852886e38)
BLOCK_SIZE = 128

_NF4_RAW: tuple[float, ...] = (
    -1.0,
    -0.6961928,
    -0.5250731,
    -0.3949175,
    -0.2844414,
    -0.1847734,
    -0.09105,
    0.0,
    0.0795803,
    0.1609302,
    0.2461123,
    0.3379152,
    0.4407098,
    0.562617,
    0.7229568,
    1.0,
)
_DYN4_RAW: tuple[float, ...] = (
    0.0,
    0.00325,
    0.00775,
    0.02125,
    0.04375,
    0.06625,
    0.08875,
    0.15625,
    0.26875,
    0.38125,
    0.49375,
    0.60625,
    0.71875,
    0.83125,
    0.94375,
    1.0,
)

NF4_LEVELS = np.array(_NF4_RAW, dtype=np.float32)
DYN4_LEVELS = np.array(_DYN4_RAW, dtype=np.float32)
_SQRT_DYN4_PY = tuple(float(np.float32(math.sqrt(x))) for x in _DYN4_RAW)
SQRT_DYN4_LEVELS = np.array(_SQRT_DYN4_PY, dtype=np.float32)
INV_DSQRT_DYN4 = np.array(
    [float(np.float32(1.0 / (_SQRT_DYN4_PY[i + 1] - _SQRT_DYN4_PY[i]))) for i in range(15)] + [0.0],
    dtype=np.float32,
)
NF4_MIDPOINTS = np.array(
    [float(np.float32(0.5 * (_NF4_RAW[i] + _NF4_RAW[i + 1]))) for i in range(15)],
    dtype=np.float32,
)


def sha256_grouped(raw: bytes) -> str:
    """Return SHA-256 hex digest formatted as four colon-separated 16-hex groups."""
    digest = hashlib.sha256(raw).hexdigest()
    return ":".join(digest[i : i + 16] for i in range(0, 64, 16))


def mul_hi_lo_u32(a: np.ndarray, b: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (hi, lo) 32-bit halves of unsigned 32x32->64 multiplication."""
    prod = (a.astype(np.uint64) & np.uint64(U32_MASK)) * np.uint64(b)
    return (
        ((prod >> np.uint64(32)) & np.uint64(U32_MASK)).astype(np.uint32),
        (prod & np.uint64(U32_MASK)).astype(np.uint32),
    )


def _philox_init(
    seed: int,
    offsets: np.ndarray,
    step_counter: int,
) -> tuple[list[np.ndarray], list[np.uint32]]:
    offs = np.asarray(offsets, dtype=np.int64).view(np.uint64)
    c0 = (offs & np.uint64(U32_MASK)).astype(np.uint32)
    c1 = ((offs >> np.uint64(32)) & np.uint64(U32_MASK)).astype(np.uint32)
    st = int(step_counter) & 0xFFFFFFFFFFFFFFFF
    c2 = np.full(c0.shape, st & U32_MASK, dtype=np.uint32)
    c3 = np.full(c0.shape, (st >> 32) & U32_MASK, dtype=np.uint32)
    keys = [np.uint32(int(seed) & U32_MASK), np.uint32((int(seed) >> 32) & U32_MASK)]
    return [c0, c1, c2, c3], keys


def philox4x32_np(
    seed: int,
    offsets: np.ndarray,
    *,
    step_counter: int = 0,
    n_rounds: int = 7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Counter-based Random123 Philox-4x32 reference matching Metal and Triton bit-for-bit."""
    c, k = _philox_init(seed, offsets, step_counter)
    for r in range(n_rounds):
        hi0, lo0 = mul_hi_lo_u32(c[0], PHILOX_M0)
        hi1, lo1 = mul_hi_lo_u32(c[2], PHILOX_M1)
        c = [(hi1 ^ c[1] ^ k[0]).astype(np.uint32), lo1, (hi0 ^ c[3] ^ k[1]).astype(np.uint32), lo0]
        if r + 1 < n_rounds:
            k = [
                np.uint32((int(k[0]) + PHILOX_W0) & U32_MASK),
                np.uint32((int(k[1]) + PHILOX_W1) & U32_MASK),
            ]
    return c[0], c[1], c[2], c[3]


def fp32_to_bf16_sr_u16_np(x_f32: np.ndarray, r16: np.ndarray) -> np.ndarray:
    """Stochastically round FP32 to BF16 bit pattern, preserving +-0, +-Inf, quiet NaN."""
    x = np.asarray(x_f32, dtype=np.float32)
    bits = x.view(np.uint32)
    is_special = ((bits >> np.uint32(23)) & np.uint32(0xFF)) == np.uint32(255)
    is_nan = is_special & ((bits & np.uint32(0x007FFFFF)) != np.uint32(0))
    can_add = (~is_special) & ((bits & np.uint32(0x7FFFFFFF)) < np.uint32(0x7F7F0000))
    noise = np.asarray(r16, dtype=np.uint32).reshape(x.shape) & np.uint32(0xFFFF)
    added = np.where(can_add, (bits + noise).astype(np.uint32), bits)
    trunc = np.where(is_special, bits, added & np.uint32(0xFFFF0000))
    out = (trunc >> np.uint32(16)).astype(np.uint16)
    nan_q = ((bits >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16)
    return np.where(is_nan, nan_q, out)


def fp32_to_bf16_rtn_u16_np(x_f32: np.ndarray) -> np.ndarray:
    """Round FP32 to BF16 bit pattern using IEEE-754 ties-to-even."""
    bits = np.asarray(x_f32, dtype=np.float32).view(np.uint32)
    round_bias = np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    is_nan = ((bits & np.uint32(0x7F800000)) == np.uint32(0x7F800000)) & (
        (bits & np.uint32(0x007FFFFF)) != np.uint32(0)
    )
    nan_val = ((bits >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16)
    return np.where(is_nan, nan_val, ((bits + round_bias) >> np.uint32(16)).astype(np.uint16))


def bf16_u16_to_fp32_np(bf16_u16: np.ndarray) -> np.ndarray:
    """Widen raw BF16 uint16 bit patterns back to IEEE-754 FP32."""
    return (np.asarray(bf16_u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(
        np.float32
    )


def pack_uint4_np(codes: np.ndarray) -> np.ndarray:
    """Pack pairs of 4-bit codes into uint8 (even -> low nibble, odd -> high nibble)."""
    flat = np.asarray(codes, dtype=np.uint8).reshape(-1)
    return ((flat[0::2] & np.uint8(0x0F)) | ((flat[1::2] & np.uint8(0x0F)) << np.uint8(4))).astype(
        np.uint8
    )


def unpack_uint4_np(packed: np.ndarray) -> np.ndarray:
    """Unpack uint8 bytes into pairs of 4-bit codes."""
    p = np.asarray(packed, dtype=np.uint8).reshape(-1)
    out = np.empty(p.size * 2, dtype=np.uint8)
    out[0::2] = p & np.uint8(0x0F)
    out[1::2] = (p >> np.uint8(4)) & np.uint8(0x0F)
    return out
