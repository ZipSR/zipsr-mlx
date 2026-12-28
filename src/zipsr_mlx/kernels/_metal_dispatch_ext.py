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
"""Pure-Python metal_py fallback builders and launchers for Muon and emb_rowv kernels."""

from __future__ import annotations

from typing import Any

from ..core.policy import StepScalars, ZipSRConfig
from ._metal_compiler import _compile_cached, _extract_body, _import_mlx, _load_metal_parts


def get_muon_kernel(*, bf16_grad: bool = False) -> Any:
    """Compile and cache FTZ-safe INT8-RTN + UE8M0 Muon momentum Metal kernel (f32 or bf16 grad)."""
    _, raw = _load_metal_parts()
    cache_key = "zipsr_muon_int8_ue8m0_v5_bf16g" if bf16_grad else "zipsr_muon_int8_ue8m0_v5_f32g"
    body = (
        "uint rows = dims[0], cols = dims[1], n_blk = dims[2];\n"
        "float beta = fparams[0], one_m_beta = fparams[1];\n"
        "uint is_first = uparams[0], nesterov = uparams[1];\n"
        "uint2 tgid = uint2(threadgroup_position_in_grid.x, threadgroup_position_in_grid.y);\n"
        "uint tid = thread_index_in_threadgroup;\n"
        + _extract_body(raw, "zipsr_muon_int8_ue8m0_kernel")
    )
    return _compile_cached(
        cache_key,
        ["g_in", "mq_in", "ms_in", "dims", "fparams", "uparams"],
        ["mq_out", "ms_out", "upd_bf16_out"],
        body,
    )


def get_muon_writeback_kernel(*, bf16_ortho: bool = False) -> Any:
    """Compile and cache fused Muon BF16-SR writeback Metal kernel (12 static / 6 MLX slots)."""
    _, raw = _load_metal_parts()
    cache_key = "zipsr_muon_bf16_sr_wb_v1_bf16o" if bf16_ortho else "zipsr_muon_bf16_sr_wb_v1_f32o"
    body = (
        "uint numel = dims[0];\n"
        "float decay = fparams[0], eff_lr = fparams[1];\n"
        "uint seed_lo = uparams[0], seed_hi = uparams[1];\n"
        "uint step_lo = uparams[2], step_hi = uparams[3];\n"
        "uint use_cwd = uparams[4], n_rounds = uparams[5];\n"
        "uint gid = thread_position_in_grid.x;\n"
        + _extract_body(raw, "zipsr_muon_bf16_sr_writeback_kernel")
    )
    return _compile_cached(
        cache_key,
        ["p_in", "o_in", "dims", "fparams", "uparams"],
        ["p_out"],
        body,
    )


def _validate_muon_inputs(
    g_buf: Any, mq_in: Any, ms_in: Any, rows: int, cols: int, n_blk: int, beta: float, mx: Any
) -> None:
    if not (0.0 <= float(beta) < 1.0):
        raise ValueError(f"launch_muon_int8 requires 0.0 <= beta < 1.0, got {beta}")
    if getattr(g_buf, "dtype", None) not in (mx.float32, mx.uint16):
        raise TypeError(
            f"g_in must resolve to mx.float32 or mx.uint16, got {getattr(g_buf, 'dtype', None)}"
        )
    if (
        tuple(getattr(mq_in, "shape", ())) != (rows, cols)
        or getattr(mq_in, "dtype", None) != mx.int8
    ):
        raise ValueError(
            f"mq_in mismatch: expected shape={(rows, cols)} dtype={mx.int8}, "
            f"got shape={getattr(mq_in, 'shape', None)} dtype={getattr(mq_in, 'dtype', None)}"
        )
    if (
        tuple(getattr(ms_in, "shape", ())) != (rows, n_blk)
        or getattr(ms_in, "dtype", None) != mx.uint8
    ):
        raise ValueError(
            f"ms_in mismatch: expected shape={(rows, n_blk)} dtype={mx.uint8}, "
            f"got shape={getattr(ms_in, 'shape', None)} dtype={getattr(ms_in, 'dtype', None)}"
        )


def launch_muon_int8(
    g_f32: Any,
    mq_in: Any,
    ms_in: Any,
    *,
    beta: float = 0.95,
    is_first: bool = True,
    nesterov: bool = True,
) -> tuple[Any, Any, Any]:
    """Launch one FTZ-safe INT8-RTN + UE8M0 Muon step on Metal (native BF16 or FP32 grad)."""
    if len(g_f32.shape) != 2:
        raise ValueError(f"launch_muon_int8 expects 2D gradient, got shape {g_f32.shape}")
    rows, cols = int(g_f32.shape[0]), int(g_f32.shape[1])
    if rows <= 0 or cols <= 0:
        raise ValueError(f"launch_muon_int8 requires positive dimensions, got ({rows}, {cols})")
    mx = _import_mlx()
    n_blk = (cols + 127) // 128
    is_bf16_g = getattr(g_f32, "dtype", None) == mx.bfloat16
    g_buf = g_f32.view(mx.uint16) if is_bf16_g else g_f32.astype(mx.float32)
    _validate_muon_inputs(g_buf, mq_in, ms_in, rows, cols, n_blk, beta, mx)
    dims = mx.array([rows, cols, n_blk], dtype=mx.uint32)
    fparams = mx.array([float(beta), 1.0 - float(beta)], dtype=mx.float32)
    uparams = mx.array([1 if is_first else 0, 1 if nesterov else 0], dtype=mx.uint32)
    return get_muon_kernel(bf16_grad=is_bf16_g)(
        inputs=[g_buf, mq_in, ms_in, dims, fparams, uparams],
        output_shapes=[(rows, cols), (rows, n_blk), (rows, cols)],
        output_dtypes=[mx.int8, mx.uint8, mx.uint16],
        grid=(n_blk * 64, rows, 1),
        threadgroup=(64, 1, 1),
    )


def launch_muon_bf16_sr_writeback(
    p_u16: Any,
    o_in: Any,
    *,
    decay: float,
    eff_lr: float,
    seed: int = 42,
    step: int = 1,
    n_rounds: int = 7,
    use_cwd: bool = False,
) -> Any:
    """Launch fused Muon BF16-SR writeback Metal Kernel 4 (strict SG-1 CWD sign predicate)."""
    mx = _import_mlx()
    numel = int(getattr(p_u16, "size", -1))
    if numel <= 0 or int(getattr(o_in, "size", -1)) != numel:
        raise ValueError(f"Invalid writeback sizes: p={numel}, o={getattr(o_in, 'size', None)}")
    if getattr(p_u16, "dtype", None) != mx.uint16:
        raise TypeError(f"p_u16 must have dtype mx.uint16, got {getattr(p_u16, 'dtype', None)}")
    is_bf16_o = getattr(o_in, "dtype", None) == mx.bfloat16
    o_buf = o_in.view(mx.uint16) if is_bf16_o else o_in.astype(mx.float32)
    dims = mx.array([numel], dtype=mx.uint32)
    fparams = mx.array([float(decay), float(eff_lr)], dtype=mx.float32)
    uparams = mx.array(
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
    (p_out,) = get_muon_writeback_kernel(bf16_ortho=is_bf16_o)(
        inputs=[p_u16, o_buf, dims, fparams, uparams],
        output_shapes=[(numel,)],
        output_dtypes=[mx.uint16],
        grid=(numel, 1, 1),
        threadgroup=(min(256, numel), 1, 1),
    )
    return p_out


def get_emb_rowv_kernel(*, bf16_grad: bool = False) -> Any:
    """Compile and cache 32t Mode A dense emb_rowv Metal kernel (in_place_donated=0u fallback)."""
    _, raw = _load_metal_parts()
    cache_key = "zipsr_emb_rowv_dense_v2_bf16g" if bf16_grad else "zipsr_emb_rowv_dense_v2_f32g"
    body = (
        "constexpr bool ForceCopyOnCold = false;\n"
        "constexpr bool Vec4Fast = false;\n"
        "uint r = threadgroup_position_in_grid.x; uint tid = thread_index_in_threadgroup;\n"
        + _extract_body(raw, "zipsr_emb_rowv_dense_kernel")
    )
    return _compile_cached(
        cache_key,
        [
            "p_in", "g_in", "v_row_in", "m_q_in", "m_sc_in",
            "dims_seed_flags", "fparams", "step_u",
        ],
        ["p_out", "v_row_out", "m_q_out", "m_sc_out"],
        body,
    )  # fmt: skip


def build_emb_rowv_fparams(scalars: StepScalars, cols: int, mx: Any) -> Any:
    """Build 10-element FP32 scalar vector for Mode A dense emb_rowv Metal kernel."""
    vals = [
        scalars.lr, scalars.beta1, scalars.one_m_beta1, scalars.beta2, scalars.one_m_beta2,
        scalars.inv_bc1, scalars.inv_sqrt_bc2, scalars.eps, scalars.lr_wd_host, 1.0 / float(cols),
    ]  # fmt: skip
    arr_fn = getattr(mx, "array", None)
    return arr_fn(vals, dtype=mx.float32) if callable(arr_fn) else vals


def build_emb_rowv_dims_seed_flags(
    rows: int, cols: int, seed: int, is_first: bool, cfg: ZipSRConfig, mx: Any,
    *, in_place_donated: bool = False,
) -> Any:  # fmt: skip
    """Build 8-element uint32 metadata array for Mode A dense emb_rowv Metal kernel."""
    vals = [
        rows, cols, (cols + 127) // 128, seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF,
        1 if is_first else 0, cfg.n_rounds, 1 if in_place_donated else 0,
    ]  # fmt: skip
    arr_fn = getattr(mx, "array", None)
    return arr_fn(vals, dtype=mx.uint32) if callable(arr_fn) else vals


def build_emb_rowv_step_u(step: int, mx: Any) -> Any:
    """Build 2-element uint32 step-counter array for Mode A dense emb_rowv Metal kernel."""
    vals = [step & 0xFFFFFFFF, (step >> 32) & 0xFFFFFFFF]
    arr_fn = getattr(mx, "array", None)
    return arr_fn(vals, dtype=mx.uint32) if callable(arr_fn) else vals


def _validate_emb_rowv_inputs(
    p_u16: Any, g_buf: Any, emb_state: tuple[Any, ...], mx: Any
) -> tuple[int, int, int]:
    shape = tuple(getattr(p_u16, "shape", ()))
    if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
        raise ValueError(f"launch_emb_rowv_dense requires non-empty 2D p_u16, got {shape}")
    if len(emb_state) != 3:
        raise ValueError(f"emb_state must be a 3-tuple, got length {len(emb_state)}")
    if getattr(p_u16, "dtype", None) != mx.uint16:
        raise TypeError(f"p_u16 must have dtype mx.uint16, got {getattr(p_u16, 'dtype', None)}")
    if tuple(getattr(g_buf, "shape", ())) != shape:
        raise ValueError(f"g_in shape {getattr(g_buf, 'shape', None)} != {shape}")
    if getattr(g_buf, "dtype", None) not in (mx.float32, mx.uint16):
        raise TypeError(
            f"g_in must resolve to mx.float32 or mx.uint16, got {getattr(g_buf, 'dtype', None)}"
        )
    rows, cols = int(shape[0]), int(shape[1])
    n_blk = (cols + 127) // 128
    specs = (
        ("v_row", emb_state[0], (rows,), mx.float32),
        ("m_q_i8", emb_state[1], (rows, cols), mx.int8),
        ("m_scale_i8", emb_state[2], (rows, n_blk), mx.float32),
    )
    for label, arr, exp_shape, exp_dt in specs:
        if tuple(getattr(arr, "shape", ())) != exp_shape or getattr(arr, "dtype", None) != exp_dt:
            raise ValueError(
                f"emb_state[{label}] mismatch: expected shape={exp_shape} dtype={exp_dt}, "
                f"got shape={getattr(arr, 'shape', None)} dtype={getattr(arr, 'dtype', None)}"
            )
    return rows, cols, n_blk


def launch_emb_rowv_dense(
    p_u16: Any,
    g_in: Any,
    emb_state: tuple[Any, Any, Any],
    *,
    scalars: StepScalars,
    seed: int,
    step: int,
    is_first: bool,
    cfg: ZipSRConfig,
    fparams: Any | None = None,
    dims_seed_flags: Any | None = None,
    step_u: Any | None = None,
) -> tuple[Any, Any, Any, Any]:
    """Launch Mode A dense emb_rowv Metal fallback (always in_place_donated=False)."""
    mx = _import_mlx()
    is_bf16_g = getattr(g_in, "dtype", None) == mx.bfloat16
    g_buf = g_in.view(mx.uint16) if is_bf16_g else g_in.astype(mx.float32)
    rows, cols, n_blk = _validate_emb_rowv_inputs(p_u16, g_buf, emb_state, mx)
    fp_arr = build_emb_rowv_fparams(scalars, cols, mx) if fparams is None else fparams
    dims_arr = (
        build_emb_rowv_dims_seed_flags(rows, cols, seed, is_first, cfg, mx, in_place_donated=False)
        if dims_seed_flags is None
        else dims_seed_flags
    )
    step_arr = build_emb_rowv_step_u(step, mx) if step_u is None else step_u
    return get_emb_rowv_kernel(bf16_grad=is_bf16_g)(
        inputs=[p_u16, g_buf, *emb_state, dims_arr, fp_arr, step_arr],
        output_shapes=[(rows, cols), (rows,), (rows, cols), (rows, n_blk)],
        output_dtypes=[mx.uint16, mx.float32, mx.int8, mx.float32],
        grid=(rows * 32, 1, 1),
        threadgroup=(32, 1, 1),
    )
