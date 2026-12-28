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
"""Lazy MLX Metal 3.1 kernel compiler and launcher for ZipSR-MLX."""

from __future__ import annotations

import importlib.util
from typing import Any

from ..core.policy import StepScalars, ZipSRConfig, compute_cautious_min_phi
from ._metal_compiler import (
    _KERNEL_CACHE,
    _compile_cached,
    _extract_body,
    _import_mlx,
    _load_metal_parts,
    _read_metal_source,
    _strip_line_comments,
    _supports_compile_options,
)
from ._metal_dispatch_ext import (
    build_emb_rowv_dims_seed_flags,
    build_emb_rowv_fparams,
    build_emb_rowv_step_u,
    get_emb_rowv_kernel,
    get_muon_kernel,
    get_muon_writeback_kernel,
    launch_emb_rowv_dense,
    launch_muon_bf16_sr_writeback,
    launch_muon_int8,
)

__all__ = [
    "_KERNEL_CACHE",
    "_compile_cached",
    "_extract_body",
    "_import_mlx",
    "_load_metal_parts",
    "_read_metal_source",
    "_strip_line_comments",
    "_supports_compile_options",
    "build_adamw_dims_seed_flags",
    "build_adamw_fparams",
    "build_adamw_step_u",
    "build_emb_rowv_dims_seed_flags",
    "build_emb_rowv_fparams",
    "build_emb_rowv_step_u",
    "get_adamw_kernel",
    "get_bf16_sr_kernel",
    "get_emb_rowv_kernel",
    "get_muon_kernel",
    "get_muon_writeback_kernel",
    "get_philox_kernel",
    "launch_adamw_block128",
    "launch_emb_rowv_dense",
    "launch_muon_bf16_sr_writeback",
    "launch_muon_int8",
    "metal_kernels_available",
]


def metal_kernels_available() -> bool:
    """Return True if MLX Metal runtime is importable and GPU device is active."""
    if importlib.util.find_spec("mlx") is None or importlib.util.find_spec("mlx.core") is None:
        return False
    import mlx.core as mx

    metal_mod = getattr(mx, "metal", None)
    is_avail = getattr(metal_mod, "is_available", None)
    return bool(is_avail()) if callable(is_avail) else False


def get_philox_kernel() -> Any:
    """Compile and cache Philox-4x32 test kernel."""
    body = (
        "uint tid = thread_position_in_grid.x; uint n = dims[0];\n"
        "if (tid >= n) return;\n"
        "uint4 r = philox4x32_7(up[0], up[1], offs_lo[tid], offs_hi[tid], up[2], up[3], up[4]);\n"
        "o0[tid] = r.x; o1[tid] = r.y; o2[tid] = r.z; o3[tid] = r.w;\n"
    )
    return _compile_cached(
        "zipsr_philox4x32_v1",
        ["offs_lo", "offs_hi", "dims", "up"],
        ["o0", "o1", "o2", "o3"],
        body,
    )


def get_bf16_sr_kernel() -> Any:
    """Compile and cache BF16 stochastic rounding test kernel."""
    body = (
        "uint tid = thread_position_in_grid.x; uint n = dims[0];\n"
        "if (tid >= n) return;\n"
        "out_u16[tid] = fp32_to_bf16_sr_u16(x_in[tid], r16_in[tid]);\n"
    )
    return _compile_cached(
        "zipsr_bf16_sr_v1",
        ["x_in", "r16_in", "dims"],
        ["out_u16"],
        body,
    )


def get_adamw_kernel(*, bf16_grad: bool = False) -> Any:
    """Compile and cache 64t block-128 NF4/Dyn4 ZipSR-AdamW Metal kernel (f32 or bf16 grad)."""
    _, raw = _load_metal_parts()
    cache_key = "zipsr_adamw_nf4_dyn4_v5_bf16g" if bf16_grad else "zipsr_adamw_nf4_dyn4_v5_f32g"
    body = (
        "uint blk_id = threadgroup_position_in_grid.x; uint tid = thread_index_in_threadgroup;\n"
        + _extract_body(raw, "zipsr_adamw_nf4_dyn4_step_kernel")
    )
    return _compile_cached(
        cache_key,
        [
            "p_in", "g_in", "mq_in", "ms_in", "vq_in", "vs_in",
            "dims_seed_flags", "fparams", "step_u",
        ],
        ["p_out", "mq_out", "ms_out", "vq_out", "vs_out"],
        body,
    )  # fmt: skip


def _validate_adamw_inputs(
    p_u16: Any, g_buf: Any, q_state: tuple[Any, ...], numel: int, mx: Any
) -> None:
    if numel <= 0 or (numel % 128) != 0:
        raise ValueError(f"launch_adamw_block128 requires positive numel % 128 == 0, got {numel}")
    if len(q_state) != 4:
        raise ValueError(f"q_state must be a 4-tuple, got length {len(q_state)}")
    if getattr(p_u16, "dtype", None) != mx.uint16:
        raise TypeError(f"p_u16 must have dtype mx.uint16, got {getattr(p_u16, 'dtype', None)}")
    if int(getattr(p_u16, "size", -1)) != numel:
        raise ValueError(
            f"p_u16 size mismatch: expected {numel}, got {getattr(p_u16, 'size', None)}"
        )
    if int(getattr(g_buf, "size", -1)) != numel:
        raise ValueError(
            f"g_in size mismatch: expected {numel}, got {getattr(g_buf, 'size', None)}"
        )
    if getattr(g_buf, "dtype", None) not in (mx.float32, mx.uint16):
        raise TypeError(
            f"g_in must resolve to mx.float32 or mx.uint16, got {getattr(g_buf, 'dtype', None)}"
        )
    specs = (
        ("mq", q_state[0], numel // 2, mx.uint8),
        ("ms", q_state[1], numel // 128, mx.float32),
        ("vq", q_state[2], numel // 2, mx.uint8),
        ("vs", q_state[3], numel // 128, mx.float32),
    )
    for label, arr, exp_size, exp_dt in specs:
        if int(getattr(arr, "size", -1)) != exp_size or getattr(arr, "dtype", None) != exp_dt:
            raise ValueError(
                f"q_state[{label}] mismatch: expected size={exp_size} dtype={exp_dt}, "
                f"got size={getattr(arr, 'size', None)} dtype={getattr(arr, 'dtype', None)}"
            )


def build_adamw_fparams(scalars: StepScalars, cfg: ZipSRConfig, mx: Any) -> Any:
    """Build reusable 11-element FP32 parameter vector for one optimizer step."""
    vals = [
        *scalars.as_fparams_list(),
        compute_cautious_min_phi(cfg.cautious_max_scale, cfg.block_size),
    ]
    arr_fn = getattr(mx, "array", None)
    return arr_fn(vals, dtype=mx.float32) if callable(arr_fn) else vals


def build_adamw_dims_seed_flags(numel: int, seed: int, cfg: ZipSRConfig, mx: Any) -> Any:
    """Build cached 6-element uint32 static metadata array for a parameter."""
    vals = [
        numel, seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF,
        1 if cfg.use_cautious else 0, 1 if cfg.m_nf4_sr else 0, cfg.n_rounds,
    ]  # fmt: skip
    arr_fn = getattr(mx, "array", None)
    return arr_fn(vals, dtype=mx.uint32) if callable(arr_fn) else vals


def build_adamw_step_u(step: int, is_first: bool, mx: Any) -> Any:
    """Build reusable 3-element uint32 step-counter vector shared across all trunk leaves."""
    vals = [step & 0xFFFFFFFF, (step >> 32) & 0xFFFFFFFF, 1 if is_first else 0]
    arr_fn = getattr(mx, "array", None)
    return arr_fn(vals, dtype=mx.uint32) if callable(arr_fn) else vals


def launch_adamw_block128(
    p_u16: Any, g_f32: Any, q_state: tuple[Any, Any, Any, Any], *, numel: int,
    scalars: StepScalars, seed: int, step: int, is_first: bool, cfg: ZipSRConfig,
    fparams: Any | None = None, dims_seed_flags: Any | None = None, step_u: Any | None = None,
) -> tuple[Any, Any, Any, Any, Any]:  # fmt: skip
    """Launch one 64t block-128 ZipSR-AdamW step on Metal (native BF16 or FP32 grad)."""
    mx = _import_mlx()
    is_bf16_g = getattr(g_f32, "dtype", None) == mx.bfloat16
    g_buf = (
        g_f32.reshape((-1,)).view(mx.uint16)
        if is_bf16_g
        else g_f32.reshape((-1,)).astype(mx.float32)
    )
    _validate_adamw_inputs(p_u16, g_buf, q_state, numel, mx)
    fp_arr = build_adamw_fparams(scalars, cfg, mx) if fparams is None else fparams
    dims_arr = (
        build_adamw_dims_seed_flags(numel, seed, cfg, mx)
        if dims_seed_flags is None
        else dims_seed_flags
    )
    step_arr = build_adamw_step_u(step, is_first, mx) if step_u is None else step_u
    nb = numel // 128
    return get_adamw_kernel(bf16_grad=is_bf16_g)(
        inputs=[p_u16, g_buf, *q_state, dims_arr, fp_arr, step_arr],
        output_shapes=[(numel,), (numel // 2,), (nb,), (numel // 2,), (nb,)],
        output_dtypes=[mx.uint16, mx.uint8, mx.float32, mx.uint8, mx.float32],
        grid=(numel // 2, 1, 1),
        threadgroup=(64, 1, 1),
    )
