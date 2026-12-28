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
"""STA-F4-1/2/4 helpers: Aurora precond, Moonlight RMS-matched LR, and fast_edge routing."""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np

from ..core.arch_tokens import ATTN_DENY_SEGS, FFN_ALLOW_SEGS, NON_FFN_SENSITIVE_SEGS
from ..core.muon_oracle import step_muon_sparse_tile_bf16_sr_writeback_cpu_ref
from ..core.policy import _is_moe_protected_param
from ..kernels.metal_dispatch import launch_muon_bf16_sr_writeback, launch_muon_int8
from ..kernels.metal_sparse_muon import launch_muon_sparse_tile_bf16_sr_writeback
from ._shared import fnv1a_64, validate_numel_bounds

__all__ = ["step_muon_sparse_tile_bf16_sr_writeback_cpu_ref"]


def _extract_muon_ckpt_tensors(
    meta: dict[str, Any], tensors: dict[str, Any]
) -> tuple[dict[str, tuple[Any, Any]], dict[str, Any]]:
    muon_keys, nm_keys = meta.get("muon_keys", []), meta.get("normuon_keys", [])
    if not isinstance(muon_keys, list) or not isinstance(nm_keys, list):
        raise ValueError("ZipSRMuon muon_keys and normuon_keys must be lists")
    new_muon: dict[str, tuple[Any, Any]] = {}
    for n in muon_keys:
        mq, ms = tensors[f"muon.{n}.mq"], tensors[f"muon.{n}.ms"]
        if (
            len(mq.shape) != 2
            or len(ms.shape) != 2
            or mq.shape[0] != ms.shape[0]
            or ms.shape[1] != (int(mq.shape[1]) + 127) // 128
        ):
            raise ValueError(f"Invalid Muon tensor shapes for {n!r}: {mq.shape} vs {ms.shape}")
        new_muon[n] = (mq, ms)
    return new_muon, {n: tensors[f"normuon.{n}.v"] for n in nm_keys}


def _validate_muon_ckpt_header(meta: Any, schema_ver: int, fmt: str) -> tuple[int, float]:
    if meta.get("schema_version") != schema_ver or meta.get("format") != fmt:
        raise ValueError(f"Unsupported ZipSRMuon checkpoint header: {meta.get('format')!r}")
    step_raw, lr_raw = meta.get("step_num"), meta.get("last_lr")
    if isinstance(step_raw, bool) or not isinstance(step_raw, int) or step_raw < 0:
        raise ValueError(f"Invalid ZipSRMuon step_num: {step_raw!r}")
    if (
        isinstance(lr_raw, bool)
        or not isinstance(lr_raw, (int, float))
        or not math.isfinite(float(lr_raw))
        or float(lr_raw) < 0.0
    ):
        raise ValueError(f"Invalid ZipSRMuon last_lr: {lr_raw!r}")
    return int(step_raw), float(lr_raw)


def prevalidate_muon_ckpt(
    state: dict[str, Any], schema_ver: int, fmt: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fail-closed pre-validation of ZipSRMuon checkpoint before any state mutation."""
    meta, tensors, aux = state.get("meta"), state.get("tensors"), state.get("aux")
    if not isinstance(meta, dict) or not isinstance(tensors, dict) or not isinstance(aux, dict):
        raise ValueError("Invalid ZipSRMuon checkpoint structure (require meta, tensors, aux)")
    step_i, lr_f = _validate_muon_ckpt_header(meta, schema_ver, fmt)
    new_muon, new_nm = _extract_muon_ckpt_tensors(meta, tensors)
    parsed = {
        "muon_state": new_muon,
        "normuon_v": new_nm,
        "weight_bytes": {str(k): int(v) for k, v in (meta.get("weight_bytes") or {}).items()},
        "sparse_ages": {
            k: (np.asarray(v[0], dtype=np.uint32), np.asarray(v[1], dtype=np.uint32))
            for k, v in (meta.get("sparse_ages") or {}).items()
        },
        "sparse_steps": {str(k): int(v) for k, v in (meta.get("sparse_steps") or {}).items()},
        "step_num": step_i,
        "last_lr": lr_f,
    }
    return meta, parsed


VALID_ORTHO_PRECONDS: tuple[str, ...] = ("none", "aurora_diag")
VALID_ADJUST_LR_MODES: tuple[str, ...] = ("match_shape", "moonlight", "rms_matched", "none")
VALID_SPARSE_TILE_MODES: tuple[str, ...] = ("2d", "1d_short")

# Moonlight (Liu et al., arXiv:2502.16982v1, Section 2.2) analytic scale: 0.2 * sqrt(max(M, N)).
# For full-rank semi-orthogonal O, 0.2 / rms(O) == 0.2 * sqrt(max(M, N)) identically.
MUON_RMS_MATCHED_TARGET_RMS: float = 0.2
MUON_RMS_MATCHED_MAX_GAIN_MULT: float = 1.50
MUON_RMS_MATCHED_MIN_RMS: float = 1e-8

_ATTN_DENY_SEGS: frozenset[str] = ATTN_DENY_SEGS
_FFN_ALLOW_SEGS: frozenset[str] = FFN_ALLOW_SEGS


def validate_sta_muon_config(cfg: Any) -> None:
    """Validate STA-F4-1/2/4 fields on ZipSRMuonConfig."""
    if cfg.ortho_precond not in VALID_ORTHO_PRECONDS:
        raise ValueError(f"Unsupported ortho_precond: {cfg.ortho_precond!r}")
    if cfg.adjust_lr_mode not in VALID_ADJUST_LR_MODES:
        raise ValueError(f"Unsupported adjust_lr_mode: {cfg.adjust_lr_mode!r}")
    frac = float(cfg.sparse_tile_frac)
    if not (math.isfinite(frac) and 0.0 < frac <= 1.0):
        raise ValueError(f"sparse_tile_frac must lie in (0, 1], got {cfg.sparse_tile_frac}")
    if cfg.sparse_tile_mode not in VALID_SPARSE_TILE_MODES:
        raise ValueError(f"Unsupported sparse_tile_mode: {cfg.sparse_tile_mode!r}")
    if not isinstance(cfg.sparse_tile_ffn_only, bool):
        raise ValueError("sparse_tile_ffn_only must be a bool")


def aurora_diag_step1(u: Any, mx: Any) -> tuple[Any, Any]:
    """Aurora Alg. 3 Step 1: zero-row-safe FP32 row scaling BEFORE tall transpose."""
    m32 = u.astype(mx.float32)
    r0 = mx.sqrt(mx.sum(m32 * m32, axis=-1, keepdims=True))
    active_mask = r0 > MUON_RMS_MATCHED_MIN_RMS
    inv0 = mx.where(active_mask, 1.0 / mx.maximum(r0, MUON_RMS_MATCHED_MIN_RMS), 0.0)
    return m32 * inv0, active_mask


def aurora_diag_step2(x_mid: Any, active_mask: Any, *, tall: bool, mx: Any) -> Any:
    """Aurora Alg. 3 Step 2: op-norm <= 1.0 damped row re-balancing (no Stage-2 Frob renorm)."""
    x32 = x_mid.astype(mx.float32)
    r1 = mx.sqrt(mx.sum(x32 * x32, axis=(-2 if tall else -1), keepdims=True))
    valid = (active_mask.T if tall else active_mask) & (r1 > MUON_RMS_MATCHED_MIN_RMS)
    r1_rms = mx.sqrt(
        mx.sum(mx.where(valid, r1 * r1, 0.0)) / mx.maximum(mx.sum(valid.astype(mx.float32)), 1.0)
    )
    d2_cap = mx.where(
        valid, mx.minimum(mx.sqrt(r1_rms / mx.maximum(r1, MUON_RMS_MATCHED_MIN_RMS)), 4.0), 0.0
    )
    return x32 * (d2_cap / mx.maximum(mx.max(d2_cap), MUON_RMS_MATCHED_MIN_RMS))


def resolve_muon_eff_lr_and_decay(
    lr_f: float,
    shape: tuple[int, int],
    o_t: Any,
    mode: str,
    weight_decay: float,
    mx: Any,
) -> tuple[float, float]:
    """Compute (eff_lr, decoupled_decay) crediting Moonlight (arXiv:2502.16982v1).

    Always decouples weight decay (`1.0 - lr_f * wd`) so Moonlight/RMS-matched
    modes never amplify decay by `~24.0x` on wide FFN matrices.
    """
    rows, cols = int(shape[0]), int(shape[1])
    decay = 1.0 - lr_f * float(weight_decay)
    if mode == "match_shape":
        return lr_f * math.sqrt(max(1.0, float(rows) / float(cols))), decay
    if mode == "none":
        return lr_f, decay
    moon_gain = MUON_RMS_MATCHED_TARGET_RMS * math.sqrt(float(max(1, rows, cols)))
    if mode == "moonlight":
        return lr_f * moon_gain, decay
    o32 = o_t.astype(mx.float32)
    rms_val = float(mx.sqrt(mx.mean(o32 * o32)).item())
    if (not math.isfinite(rms_val)) or rms_val <= MUON_RMS_MATCHED_MIN_RMS:
        return 0.0, decay
    raw_gain = MUON_RMS_MATCHED_TARGET_RMS / rms_val
    return lr_f * min(raw_gain, MUON_RMS_MATCHED_MAX_GAIN_MULT * moon_gain), decay


def is_sparse_tile_eligible(
    name: str, shape: tuple[int, int], *, ffn_only: bool, frac: float
) -> bool:
    """Return True iff matrix is eligible for fast_edge block-sparse Polar Express."""
    if frac >= 1.0 or len(shape) != 2:
        return False
    rows, cols = int(shape[0]), int(shape[1])
    if min(rows, cols) < 256 or cols < 256:
        return False
    segs = name.lower().split(".")
    if _is_moe_protected_param(segs, shape) or any(s in NON_FFN_SENSITIVE_SEGS for s in segs):
        return False
    if not ffn_only:
        return True
    if any(s in _ATTN_DENY_SEGS for s in segs):
        return False
    return any(s in _FFN_ALLOW_SEGS for s in segs)


def _pick_oldest(age: np.ndarray, count: int) -> np.ndarray:
    order = np.lexsort((np.arange(age.size, dtype=np.int64), -age.astype(np.int64)))
    return np.sort(order[:count]).astype(np.int32)


def _expand_col_blocks(cb_idx: np.ndarray, cols: int) -> np.ndarray:
    parts = [np.arange(int(b) * 128, min(cols, (int(b) + 1) * 128), dtype=np.int32) for b in cb_idx]
    return np.concatenate(parts) if parts else np.empty((0,), dtype=np.int32)


def _build_lut(size: int, idx: np.ndarray) -> np.ndarray:
    lut = np.full((size,), -1, dtype=np.int32)
    lut[idx] = np.arange(idx.size, dtype=np.int32)
    return lut


def _select_2d_axes(
    row_age: np.ndarray,
    col_blk_age: np.ndarray,
    r_sel: int,
    cb_sel: int,
    step_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    row_idx = _pick_oldest(row_age, r_sel)
    cb_idx = _pick_oldest(col_blk_age, cb_sel)
    row_age += np.uint32(1)
    row_age[row_idx] = np.uint32(0)
    k_r = (row_age.size + r_sel - 1) // r_sel
    if (step_idx + 1) % k_r == 0:
        col_blk_age += np.uint32(1)
        col_blk_age[cb_idx] = np.uint32(0)
    return row_idx, cb_idx


def select_sparse_tile_indices(
    row_age: np.ndarray,
    col_blk_age: np.ndarray,
    shape: tuple[int, int],
    *,
    frac: float,
    mode: str,
    step_idx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Select 128-col-aligned sub-tile via deterministic starvation age routing."""
    rows, cols = int(shape[0]), int(shape[1])
    n_cb = (cols + 127) // 128
    r_sel = max(1, min(rows, round(rows * frac)))
    cb_sel = max(1, min(n_cb, round(n_cb * frac)))
    if mode == "2d":
        row_idx, cb_idx = _select_2d_axes(row_age, col_blk_age, r_sel, cb_sel, step_idx)
    elif rows <= cols:
        row_idx = _pick_oldest(row_age, r_sel)
        cb_idx = np.arange(n_cb, dtype=np.int32)
        row_age += np.uint32(1)
        row_age[row_idx] = np.uint32(0)
        col_blk_age[:] = np.uint32(0)
    else:
        row_idx = np.arange(rows, dtype=np.int32)
        cb_idx = _pick_oldest(col_blk_age, cb_sel)
        row_age[:] = np.uint32(0)
        col_blk_age += np.uint32(1)
        col_blk_age[cb_idx] = np.uint32(0)
    col_idx = _expand_col_blocks(cb_idx, cols)
    return row_idx, col_idx, _build_lut(rows, row_idx), _build_lut(cols, col_idx)


def _is_contiguous_range(idx: np.ndarray) -> bool:
    if idx.size == 0:
        return True
    return int(idx[-1]) - int(idx[0]) + 1 == int(idx.size)


def gather_sparse_subtile(mat: Any, row_idx: np.ndarray, col_idx: np.ndarray, mx: Any) -> Any:
    """Gather sub-tile using zero-copy slices when contiguous, else mx.take."""
    rows, cols = int(mat.shape[0]), int(mat.shape[1])
    if row_idx.size == rows:
        sub = mat
    elif _is_contiguous_range(row_idx):
        sub = mat[int(row_idx[0]) : int(row_idx[-1]) + 1, :]
    else:
        sub = mx.take(mat, mx.array(row_idx, dtype=mx.int32), axis=0)
    if col_idx.size == cols:
        return sub
    if _is_contiguous_range(col_idx):
        return sub[:, int(col_idx[0]) : int(col_idx[-1]) + 1]
    return mx.take(sub, mx.array(col_idx, dtype=mx.int32), axis=1)


def apply_sparse_normuon_post_ortho(
    o_sub: Any,
    v_full: Any | None,
    row_idx: np.ndarray,
    row_lut: np.ndarray,
    *,
    normuon_fn: Any,
    beta2: float,
    eps: float,
    v_dtype: str,
    mx: Any,
) -> tuple[Any, Any]:
    """Run NorMuon on selected rows while keeping unselected row variance unchanged."""
    rows = int(row_lut.size)
    if v_full is None:
        v_dt = mx.float32 if v_dtype == "float32" else mx.bfloat16
        v_full = mx.zeros((rows, 1), dtype=v_dt)
    v_prev_sub = mx.take(v_full, mx.array(row_idx, dtype=mx.int32), axis=0)
    o_new, v_sub = normuon_fn(o_sub, v_prev_sub, beta2=beta2, eps=eps, v_dtype=v_dtype)
    r_lut = mx.array(row_lut, dtype=mx.int32)
    safe_r = mx.maximum(r_lut, 0)
    v_out = mx.where((r_lut >= 0)[:, None], mx.take(v_sub, safe_r, axis=0), v_full)
    return o_new, v_out


def writeback_muon_sparse_tile(
    p: Any,
    o_sub: Any,
    row_lut: np.ndarray,
    col_lut: np.ndarray,
    *,
    decay: float,
    eff_lr: float,
    seed: int,
    step_bc: int,
    n_rounds: int,
    use_cwd: bool,
    mx: Any,
) -> Any:
    """Write back sparse tile via Metal Kernel 4v (BF16) or exact FP32 fallback."""
    r_lut = mx.array(row_lut, dtype=mx.int32)
    c_lut = mx.array(col_lut, dtype=mx.int32)
    full_shape = (int(p.shape[0]), int(p.shape[1]))
    if p.dtype == mx.bfloat16:
        out = launch_muon_sparse_tile_bf16_sr_writeback(
            p.reshape((-1,)).view(mx.uint16), o_sub, r_lut, c_lut,
            full_shape=full_shape, decay=decay, eff_lr=eff_lr,
            seed=seed, step=step_bc, n_rounds=n_rounds, use_cwd=use_cwd,
        )  # fmt: skip
        return out.view(mx.bfloat16).reshape(p.shape)
    p32 = p.astype(mx.float32)
    sel = (r_lut[:, None] >= 0) & (c_lut[None, :] >= 0)
    o_rows = mx.take(o_sub.astype(mx.float32), mx.maximum(r_lut, 0), axis=0)
    o_full = mx.take(o_rows, mx.maximum(c_lut, 0), axis=1)
    eff_d = mx.where((p32 * o_full) > 0.0, decay, 1.0) if use_cwd else decay
    upd = p32 * eff_d - eff_lr * o_full
    return mx.where(sel, upd, p32).astype(p.dtype)


def _sum_muon_state_bytes(
    muon_state: dict[str, tuple[Any, Any]], weight_bytes: dict[str, int]
) -> tuple[int, int, int, int]:
    n_p = w_b = mq_b = ms_b = 0
    for k, pair in muon_state.items():
        n_p += int(pair[0].size)
        w_b += weight_bytes.get(k, int(pair[0].size) * 2)
        mq_b += int(pair[0].nbytes)
        ms_b += int(pair[1].nbytes)
    return n_p, w_b, mq_b, ms_b


def compute_muon_memory_bytes(
    muon_state: dict[str, tuple[Any, Any]],
    weight_bytes: dict[str, int],
    normuon_v: dict[str, Any],
    sparse_ages: dict[str, tuple[np.ndarray, np.ndarray]],
) -> dict[str, int | float]:
    """Compute exact shape-derived byte accounting across Muon, NorMuon, and age vectors."""
    n_p, w_b, mq_b, ms_b = _sum_muon_state_bytes(muon_state, weight_bytes)
    nm_b = sum(int(v.nbytes) for v in normuon_v.values())
    age_b = sum(int(p[0].nbytes + p[1].nbytes) for p in sparse_ages.values())
    return {
        "muon_2d_tensors": len(muon_state),
        "muon_2d_params": n_p,
        "muon_weight_bytes": w_b,
        "muon_mq_bytes": mq_b,
        "muon_ms_bytes": ms_b,
        "normuon_v_bytes": nm_b,
        "sparse_age_bytes": age_b,
        "muon_2d_bytes_per_param": (float(w_b + mq_b + ms_b + nm_b + age_b) / float(n_p))
        if n_p
        else 0.0,
    }


def _norm_pe_input(x32: Any, w_dt: Any, ortho_method: str, mx: Any, *, variant: str = "") -> Any:
    eps = 1e-6 if ortho_method == "polar_express" else 1e-7
    mult = 1.0 if variant.endswith("_1p02") else (1.01 if ortho_method == "polar_express" else 1.0)
    x = (x32 / (mx.sqrt(mx.sum(x32 * x32)) * mult + eps)).astype(w_dt)
    mx.eval(x)
    return x


def aurora_polar_express_run(
    u: Any, coeffs: tuple[Any, ...], w_dt: Any, method: str, pe_fn: Any, mx: Any
) -> Any:
    """Run Aurora Alg. 3 embedded damped alternating 2-step Polar Express (0 extra GEMMs)."""
    tall = int(u.shape[0]) > int(u.shape[1])
    m_eq, mask = aurora_diag_step1(u, mx)
    x = _norm_pe_input(m_eq.T if tall else m_eq, w_dt, method, mx)
    if len(coeffs) <= 1:
        out = pe_fn(x, coeffs, w_dt, mx)
    else:
        s1 = min(2, max(1, len(coeffs) - 1))
        x_mid = pe_fn(x, coeffs[:s1], w_dt, mx)
        x2 = aurora_diag_step2(x_mid, mask, tall=tall, mx=mx).astype(w_dt)
        mx.eval(x2)
        out = pe_fn(x2, coeffs[s1:], w_dt, mx)
    res = mx.contiguous(out.T) if (tall and hasattr(mx, "contiguous")) else (out.T if tall else out)
    mx.eval(res)
    return res


def muon_param_seed(base_seed: int, name: str, seed_mode: str) -> int:
    if seed_mode == "hsdp_blake2b":
        digest = hashlib.blake2b(name.encode("utf-8"), digest_size=8).digest()
        return (int(base_seed) ^ int.from_bytes(digest, "little")) & 0xFFFFFFFFFFFFFFFF
    return (int(base_seed) ^ fnv1a_64(name)) & 0xFFFFFFFFFFFFFFFF


def resolve_work_dtype(work_dtype: str | Any, mx: Any) -> Any:
    fp16_dt = getattr(mx, "float16", None)
    if work_dtype == "float16" or (fp16_dt is not None and work_dtype == fp16_dt):
        raise ValueError(
            "Polar Express forbids float16 due to exponent overflow; use bfloat16/float32."
        )
    if work_dtype in ("bfloat16", mx.bfloat16):
        return mx.bfloat16
    if work_dtype in ("float32", mx.float32):
        return mx.float32
    raise ValueError(f"Unsupported Polar Express work_dtype: {work_dtype!r}")


def _dispatch_muon_int8_ext(
    ext: Any,
    g: Any,
    mq_in: Any,
    ms_in: Any,
    cfg: Any,
    is_first: bool,
    mx: Any,
    return_norm_sq: bool,
) -> tuple[Any, ...]:
    rows, cols = int(g.shape[0]), int(g.shape[1])
    is_bf16_g = getattr(g, "dtype", None) == mx.bfloat16
    outs = ext.zipsr_muon_int8_step(
        g if is_bf16_g else g.astype(mx.float32),
        mq_in,
        ms_in,
        mx.array([rows, cols, (cols + 127) // 128], dtype=mx.uint32),
        mx.array([float(cfg.momentum), 1.0 - float(cfg.momentum)], dtype=mx.float32),
        mx.array([1 if is_first else 0, 1 if cfg.nesterov else 0], dtype=mx.uint32),
        bf16_grad=is_bf16_g,
        return_norm_sq=return_norm_sq,
    )
    return (outs[0], outs[1], outs[2], outs[3]) if return_norm_sq else (outs[0], outs[1], outs[2])


def dispatch_muon_int8(
    name: str,
    g: Any,
    mq_in: Any,
    ms_in: Any,
    cfg: Any,
    is_first: bool,
    mx: Any,
    ext: Any | None,
    *,
    return_norm_sq: bool = False,
) -> tuple[Any, ...]:
    validate_numel_bounds(name, int(g.shape[0]) * int(g.shape[1]), require_block128=False)
    if ext is not None:
        return _dispatch_muon_int8_ext(ext, g, mq_in, ms_in, cfg, is_first, mx, return_norm_sq)
    mq_out, ms_out, upd_u16 = launch_muon_int8(
        g, mq_in, ms_in, beta=cfg.momentum, is_first=is_first, nesterov=cfg.nesterov
    )
    if return_norm_sq:
        upd_b = upd_u16.view(mx.bfloat16)
        return mq_out, ms_out, upd_b, mx.sum(upd_b.astype(mx.float32) ** 2, keepdims=True)
    return mq_out, ms_out, upd_u16


def dispatch_muon_bf16_writeback(
    p: Any, o_t: Any, decay: float, eff_lr: float, seed: int, step_bc: int,
    n_rounds: int, use_cwd: bool, mx: Any, ext: Any | None,
) -> Any:  # fmt: skip
    if ext is not None:
        is_bf16_o = getattr(o_t, "dtype", None) == mx.bfloat16
        o_in = o_t if is_bf16_o else o_t.astype(mx.float32)
        dims = mx.array([int(p.size)], dtype=mx.uint32)
        fparams = mx.array([float(decay), float(eff_lr)], dtype=mx.float32)
        uparams = mx.array(
            [
                seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF,
                step_bc & 0xFFFFFFFF, (step_bc >> 32) & 0xFFFFFFFF,
                1 if use_cwd else 0, int(n_rounds),
            ],
            dtype=mx.uint32,
        )  # fmt: skip
        return ext.zipsr_muon_writeback(p, o_in, dims, fparams, uparams, bf16_ortho=is_bf16_o)
    p_u16 = p.reshape((-1,)).view(mx.uint16)
    o_flat = o_t.reshape((-1,))
    out = launch_muon_bf16_sr_writeback(
        p_u16, o_flat, decay=decay, eff_lr=eff_lr, seed=seed,
        step=step_bc, n_rounds=n_rounds, use_cwd=use_cwd,
    )  # fmt: skip
    return out.view(mx.bfloat16).reshape(p.shape)
