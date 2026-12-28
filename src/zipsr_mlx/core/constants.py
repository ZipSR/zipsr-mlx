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


# Polar Express coefficients (arXiv:2505.16932v5) plus optional prebaked 1.02 smooth-knee
# 8-bit/6-bit enums (recommended for INT8-UE8M0 ZipSRMuon: polar_express_variant="smooth_knee_8bit_1p02").
# NEVER divide any *_1p02 variant a second time by 1.01 or 1.02; 4-bit is intentionally omitted.
POLAR_EXPRESS_COEFFS: dict[str, tuple[tuple[float, float, float], ...]] = {
    "nanochat_prebaked_1p02": (
        (8.156554524902461, -22.48329292557795, 15.878769915207462),
        (4.042929935166739, -2.808917465908714, 0.5000178451051316),
        (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
        (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
        (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
    ),
    "paper_v5_1p01_unbuffered_last": (
        (8.205160414005574, -22.901934987056048, 16.460724910180314),
        (4.066395159942775, -2.861154086755143, 0.518399522669474),
        (3.909594904437915, -2.823351735039516, 0.525036976939003),
        (3.285564017198615, -2.415301959635945, 0.485294065527909),
        (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    ),
    "smooth_knee_8bit_1p02": (
        (5.16914933670535, -5.458679604344805, 0.7152506578368151),
        (4.220687660909013, -2.789131269816539, 0.5063764415977041),
        (2.375027047114492, -0.8977290981985204, 0.11991167167196295),
        (2.5788511291265164, -1.127670075384295, 0.09549050476844934),
        (2.2450830580065575, -1.5845122306118162, 0.3922058448115416),
    ),
    "smooth_knee_6bit_1p02": (
        (6.34646874301518, -12.843894068332762, 8.358881275785349),
        (1.7259322894870215, -0.9752680919831803, 0.16127647551032584),
        (2.138448662767934, 0.0020910318944648756, -1.5041434836500984),
        (1.4487628847153646, -1.8494137231463088, 0.7101523491141057),
        (3.5362270281033847, -1.7555261026555669, -18.020838133970628),
    ),
}
NS5_COEFFS: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)

# Independently refitted Schatten-4 Remez coefficients for steps < 5 (never slice 5-step tables).
# Only step counts that pass the 512x256 high-rank ||O^T O - I||_2 <= 0.25 gate (incl. all-BF16 RTN)
# are registered: smooth_knee_8bit_1p02 s4 worst=0.207176 (PASS); s3 worst=1.297456 (REJECTED).
POLAR_EXPRESS_COEFFS_BY_STEPS: dict[tuple[str, int], tuple[tuple[float, float, float], ...]] = {
    ("smooth_knee_8bit_1p02", 4): (
        (4.15417607648586, -11.754520463747907, 8.365951000278892),
        (4.134576219218343, -11.616435848972795, 8.36578486693424),
        (3.883542744279056, -9.731746157241062, 6.759449771364237),
        (3.360317015355637, -5.486462731234994, 3.1935975884284513),
    ),
}


def resolve_polar_express_coeffs(
    variant: str, steps: int
) -> tuple[tuple[float, float, float], ...]:
    """Return validated Polar Express coefficients without silently truncating 5-step Remez tables."""
    if variant not in POLAR_EXPRESS_COEFFS:
        raise ValueError(f"Unsupported polar_express_variant: {variant!r}")
    if steps == 5:
        return POLAR_EXPRESS_COEFFS[variant]
    key = (variant, int(steps))
    if key in POLAR_EXPRESS_COEFFS_BY_STEPS:
        return POLAR_EXPRESS_COEFFS_BY_STEPS[key]
    raise ValueError(
        f"No Schatten-4 refitted Polar Express coefficients registered for "
        f"variant={variant!r}, steps={steps}; slicing 5-step Remez tables is forbidden."
    )
