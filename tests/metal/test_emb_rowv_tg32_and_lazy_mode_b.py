# Copyright 2026 A2O Labs (Apache-2.0).
"""Live Metal acceptance tests for emb_rowv Mode A (single-SIMD WAR guard) & Mode B lazy."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pytest

from zipsr_mlx.core.emb_rowv_oracle import step_emb_rowv_cpu_ref
from zipsr_mlx.core.policy import ZipSRConfig, compute_step_scalars
from zipsr_mlx.kernels._ext_loader import try_load_cpp_extension
from zipsr_mlx.kernels.metal_dispatch import (
    build_emb_rowv_dims_seed_flags,
    build_emb_rowv_fparams,
    build_emb_rowv_step_u,
    metal_kernels_available,
)
from zipsr_mlx.optim._emb_lazy_ops import LazyEmbCoastSchedule, dedup_and_segment_sum_rows

pytestmark = [
    pytest.mark.metal,
    pytest.mark.skipif(not metal_kernels_available(), reason="Apple Silicon MLX Metal required"),
]


def _sha16_emb(p: np.ndarray, vr: np.ndarray, mq: np.ndarray, ms: np.ndarray) -> str:
    h = hashlib.sha256()
    for a in (p, vr, mq, ms):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


def _assert_zero_diff_halves(
    ref: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    got: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    label: str,
) -> None:
    p_ref, v_ref, mq_ref, ms_ref = ref
    p_got, v_got, mq_got, ms_got = got
    idx = np.arange(p_ref.shape[1])
    lo = idx % 128 < 64
    hi = ~lo
    assert int(np.count_nonzero(p_ref[:, lo] != p_got[:, lo])) == 0, f"{label}: p_out lo diff"
    if np.any(hi):
        assert int(np.count_nonzero(p_ref[:, hi] != p_got[:, hi])) == 0, f"{label}: p_out hi diff"
    assert int(np.count_nonzero(v_ref != v_got)) == 0, f"{label}: v_row diff"
    assert int(np.count_nonzero(mq_ref != mq_got)) == 0, f"{label}: m_q diff"
    assert int(np.count_nonzero(ms_ref != ms_got)) == 0, f"{label}: m_sc diff"


def _unpack_emb(outs: list[Any], mx: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.array(outs[0].view(mx.uint16), dtype=np.uint16),
        np.array(outs[1], dtype=np.float32),
        np.array(outs[2], dtype=np.int8),
        np.array(outs[3], dtype=np.float32),
    )


def _run_dense_repeat(
    ext: Any,
    mx: Any,
    p0: np.ndarray,
    g_in: np.ndarray,
    v0: np.ndarray,
    mq0: np.ndarray,
    ms0: np.ndarray,
    dims: Any,
    fp: Any,
    stu: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pm = mx.array(p0).view(mx.bfloat16)
    gm = mx.array(g_in)
    vm = mx.array(v0)
    mqm = mx.array(mq0)
    msm = mx.array(ms0)
    mx.eval(pm, gm, vm, mqm, msm)
    outs = ext.zipsr_emb_rowv_dense_step(pm, gm, vm, mqm, msm, dims, fp, stu, bf16_grad=False)
    del pm, vm, mqm, msm
    mx.eval(*outs)
    return _unpack_emb(outs, mx)


def test_emb_rowv_dense_repeat_zero_diff_and_oracle_parity() -> None:
    """Reproduce prior WAR scenario 3x on Step 2 & 3: 0 diffs (both halves) & 0-bit oracle."""
    import mlx.core as mx

    ext = try_load_cpp_extension(strict=True, required_symbols=("zipsr_emb_rowv_dense_step",))
    assert ext is not None
    cfg = ZipSRConfig(learning_rate=1e-3, weight_decay=0.01, seed=42, emb_state_mode="row_v_int8_m")
    for cols in (128, 131, 512):
        rows = 64
        n_blk = (cols + 127) // 128
        rng = np.random.default_rng(7 + cols)
        p0 = (
            rng.standard_normal((rows, cols)).astype(np.float32).view(np.uint32) >> np.uint32(16)
        ).astype(np.uint16)
        g_in = rng.standard_normal((rows, cols)).astype(np.float32) * 0.1
        v0 = np.abs(rng.standard_normal(rows).astype(np.float32)) * 0.01
        mq0 = rng.integers(-50, 50, size=(rows, cols), dtype=np.int8)
        ms0 = np.full((rows, n_blk), 1e-3, dtype=np.float32)
        dims = build_emb_rowv_dims_seed_flags(
            rows, cols, cfg.seed, False, cfg, mx, in_place_donated=True
        )
        mx.eval(dims)
        for step in (2, 3):
            ref = step_emb_rowv_cpu_ref(p0, g_in, v0, mq0, ms0, step=step, cfg=cfg)
            ref_sha = _sha16_emb(*ref)
            fp = build_emb_rowv_fparams(compute_step_scalars(cfg, step=step), cols, mx)
            stu = build_emb_rowv_step_u(step, mx)
            mx.eval(fp, stu)
            reps = [
                _run_dense_repeat(ext, mx, p0, g_in, v0, mq0, ms0, dims, fp, stu) for _ in range(3)
            ]
            for got in reps:
                assert _sha16_emb(*got) == ref_sha, f"oracle diff cols={cols} step={step}"
                _assert_zero_diff_halves(ref, got, f"modeA_c{cols}_s{step}")
            _assert_zero_diff_halves(reps[0], reps[1], f"modeA_r01_c{cols}_s{step}")
            _assert_zero_diff_halves(reps[0], reps[2], f"modeA_r02_c{cols}_s{step}")


def _run_lazy_once(
    ext: Any,
    mx: Any,
    state0: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    g_uniq: Any,
    uniq_ids: Any,
    tables: tuple[Any, Any, Any, Any],
    dims: Any,
    fp: Any,
    mode: int,
) -> list[Any]:
    p0, v0, mq0, ms0, ls0 = state0
    pm = mx.array(p0).view(mx.bfloat16)
    vm = mx.array(v0)
    mqm = mx.array(mq0)
    msm = mx.array(ms0)
    lsm = mx.array(ls0)
    mx.eval(pm, vm, mqm, msm, lsm)
    outs = ext.zipsr_emb_rowv_lazy_step(
        pm, g_uniq, uniq_ids, vm, mqm, msm, lsm,
        tables[0], tables[1], tables[2], tables[3], dims, fp,
        bf16_grad=False, force_grid_mode=mode,
    )  # fmt: skip
    del pm, vm, mqm, msm, lsm
    mx.eval(*outs)
    return list(outs)


def _check_lazy_cols(
    ext: Any, mx: Any, sched: LazyEmbCoastSchedule, cfg: ZipSRConfig, cols: int
) -> tuple[list[Any], tuple[int, int, int]]:
    rows = 64
    n_blk = (cols + 127) // 128
    rng = np.random.default_rng(99 + cols)
    p0 = (
        rng.standard_normal((rows, cols)).astype(np.float32).view(np.uint32) >> np.uint32(16)
    ).astype(np.uint16)
    v0 = np.abs(rng.standard_normal(rows).astype(np.float32)) * 0.01
    mq0 = rng.integers(-40, 40, size=(rows, cols), dtype=np.int8)
    ms0 = np.full((rows, n_blk), 1e-3, dtype=np.float32)
    ls0 = np.full((rows,), 1, dtype=np.uint32)
    ids_raw = np.array([5, 1, 5, 12, 1, 30], dtype=np.int64)
    g_raw = rng.standard_normal((ids_raw.size, cols)).astype(np.float32) * 0.1
    uniq_ids, g_uniq = dedup_and_segment_sum_rows(ids_raw, g_raw, rows, mx)
    last_outs: list[Any] = []
    for step in (2, 3):
        tables = sched.build_gpu_tables(step - 1, mx)
        sc = compute_step_scalars(cfg, step=step)
        dims = mx.array(
            [int(uniq_ids.size), rows, cols, n_blk, cfg.seed & 0xFFFFFFFF,
             (cfg.seed >> 32) & 0xFFFFFFFF, step, cfg.n_rounds],
            dtype=mx.uint32,
        )  # fmt: skip
        fp = mx.array(
            [sc.lr, sc.beta1, sc.one_m_beta1, sc.beta2, sc.one_m_beta2,
             sc.inv_bc1, sc.inv_sqrt_bc2, sc.eps, sc.lr_wd_host, 1.0 / float(cols)],
            dtype=mx.float32,
        )  # fmt: skip
        mode_refs: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
        for mode in (1, 2):
            reps: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
            for _ in range(3):
                outs = _run_lazy_once(
                    ext, mx, (p0, v0, mq0, ms0, ls0), g_uniq, uniq_ids, tables, dims, fp, mode
                )
                reps.append(_unpack_emb(outs, mx))
                last_outs = outs
            _assert_zero_diff_halves(reps[0], reps[1], f"lazy_m{mode}_c{cols}_s{step}_r1")
            _assert_zero_diff_halves(reps[0], reps[2], f"lazy_m{mode}_c{cols}_s{step}_r2")
            mode_refs[mode] = reps[0]
        _assert_zero_diff_halves(mode_refs[1], mode_refs[2], f"lazy_1d_vs_2d_c{cols}_s{step}")
    return last_outs, (rows, cols, n_blk)


def test_emb_rowv_lazy_grid_parity_and_idempotent_flush() -> None:
    """Assert 3x determinism across Mode B 1D/2D (Step 2/3, odd cols), 1D==2D, and 2x flush."""
    import mlx.core as mx

    ext = try_load_cpp_extension(
        strict=True, required_symbols=("zipsr_emb_rowv_lazy_step", "zipsr_emb_rowv_lazy_flush")
    )
    assert ext is not None
    cfg = ZipSRConfig(
        learning_rate=1e-3, weight_decay=0.01, seed=42, emb_state_mode="lazy_row_v_int8_m"
    )
    sched = LazyEmbCoastSchedule(cfg)
    for _ in range(4):
        sched.advance_step(1e-3)
    final_outs: list[Any] = []
    final_meta = (64, 2048, 16)
    for cols in (131, 512, 2048, 2051):
        outs, meta = _check_lazy_cols(ext, mx, sched, cfg, cols)
        if cols == 2048:
            final_outs, final_meta = outs, meta
    rows, cols, n_blk = final_meta
    fd, fa, fb1, fb2 = sched.build_gpu_tables(4, mx)
    fdims = mx.array(
        [rows, cols, n_blk, 4, cfg.seed & 0xFFFFFFFF, (cfg.seed >> 32) & 0xFFFFFFFF, cfg.n_rounds],
        dtype=mx.uint32,
    )
    ffp = mx.array([cfg.beta2, cfg.eps], dtype=mx.float32)
    f1 = ext.zipsr_emb_rowv_lazy_flush(
        final_outs[0], final_outs[1], final_outs[2], final_outs[3], final_outs[4],
        fd, fa, fb1, fb2, fdims, ffp,
    )  # fmt: skip
    del final_outs
    mx.eval(*f1)
    s1 = _sha16_emb(*_unpack_emb(list(f1), mx))
    f2 = ext.zipsr_emb_rowv_lazy_flush(
        f1[0], f1[1], f1[2], f1[3], f1[4], fd, fa, fb1, fb2, fdims, ffp
    )
    del f1
    mx.eval(*f2)
    s2 = _sha16_emb(*_unpack_emb(list(f2), mx))
    assert s1 == s2
