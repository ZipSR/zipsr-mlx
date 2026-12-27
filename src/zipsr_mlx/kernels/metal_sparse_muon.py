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
"""Metal Kernel 4v launcher for block-sparse tile Muon BF16-SR writeback."""

from __future__ import annotations

from typing import Any

from .metal_dispatch import (
    _compile_cached,
    _extract_body,
    _import_mlx,
    _load_metal_parts,
)


def get_muon_sparse_tile_writeback_kernel(*, bf16_ortho: bool = False) -> Any:
    """Compile and cache Kernel 4v (8 MLX buffer slots, <= 31)."""
    _, raw = _load_metal_parts()
    suffix = "bf16o" if bf16_ortho else "f32o"
    cache_key = f"zipsr_muon_sparse_tile_wb_v1_{suffix}"
    body = "uint gid = thread_position_in_grid.x;\n" + _extract_body(
        raw, "zipsr_muon_sparse_tile_bf16_sr_writeback_kernel"
    )
    return _compile_cached(
        cache_key,
        [
            "p_in",
            "o_sub",
            "row_lut",
            "col_lut",
            "dims_u32",
            "fparams",
            "seed_step_u32",
        ],
        ["p_out"],
        body,
    )


def _validate_sparse_wb_inputs(
    p_u16: Any,
    o_sub: Any,
    row_lut: Any,
    col_lut: Any,
    full_shape: tuple[int, int],
    mx: Any,
) -> tuple[int, int, int]:
    if len(full_shape) != 2 or full_shape[0] <= 0 or full_shape[1] <= 0:
        raise ValueError(f"full_shape must be positive 2D, got {full_shape}")
    full_rows, full_cols = int(full_shape[0]), int(full_shape[1])
    numel = full_rows * full_cols
    if getattr(p_u16, "dtype", None) != mx.uint16 or int(getattr(p_u16, "size", -1)) != numel:
        raise ValueError("p_u16 must be uint16 matching full_shape numel")
    if tuple(getattr(row_lut, "shape", ())) != (full_rows,) or (
        getattr(row_lut, "dtype", None) != mx.int32
    ):
        raise ValueError(f"row_lut must be int32 shape ({full_rows},)")
    if tuple(getattr(col_lut, "shape", ())) != (full_cols,) or (
        getattr(col_lut, "dtype", None) != mx.int32
    ):
        raise ValueError(f"col_lut must be int32 shape ({full_cols},)")
    o_shape = tuple(getattr(o_sub, "shape", ()))
    if len(o_shape) != 2 or o_shape[0] <= 0 or o_shape[1] <= 0:
        raise ValueError(f"o_sub must be positive 2D, got {o_shape}")
    return numel, full_cols, int(o_shape[1])


def launch_muon_sparse_tile_bf16_sr_writeback(
    p_u16: Any,
    o_sub: Any,
    row_lut: Any,
    col_lut: Any,
    *,
    full_shape: tuple[int, int],
    decay: float,
    eff_lr: float,
    seed: int = 42,
    step: int = 1,
    n_rounds: int = 7,
    use_cwd: bool = False,
) -> Any:
    """Launch Kernel 4v block-sparse BF16-SR writeback with global_gid Philox."""
    mx = _import_mlx()
    numel, full_cols, c_sel = _validate_sparse_wb_inputs(
        p_u16, o_sub, row_lut, col_lut, full_shape, mx
    )
    is_bf16_o = getattr(o_sub, "dtype", None) == mx.bfloat16
    o_buf = (
        o_sub.reshape((-1,)).view(mx.uint16)
        if is_bf16_o
        else o_sub.reshape((-1,)).astype(mx.float32)
    )
    dims_u32 = mx.array([numel, full_cols, c_sel], dtype=mx.uint32)
    fparams = mx.array([float(decay), float(eff_lr)], dtype=mx.float32)
    seed_step_u32 = mx.array(
        [
            seed & 0xFFFFFFFF,
            (seed >> 32) & 0xFFFFFFFF,
            step & 0xFFFFFFFF,
            (step >> 32) & 0xFFFFFFFF,
            1 if use_cwd else 0,
            int(n_rounds),
        ],
        dtype=mx.uint32,
    )
    (p_out,) = get_muon_sparse_tile_writeback_kernel(bf16_ortho=is_bf16_o)(
        inputs=[p_u16, o_buf, row_lut, col_lut, dims_u32, fparams, seed_step_u32],
        output_shapes=[(numel,)],
        output_dtypes=[mx.uint16],
        grid=(numel, 1, 1),
        threadgroup=(min(256, numel), 1, 1),
    )
    return p_out
