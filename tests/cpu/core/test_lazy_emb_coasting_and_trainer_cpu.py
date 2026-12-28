# Copyright 2026 A2O Labs (Apache-2.0).
"""Zero-mock CPU tests for Mode B lazy emb_rowv coasting, dedup, and split-graph trainer."""

from __future__ import annotations

import math

import numpy as np
import pytest

from zipsr_mlx.core.policy import ZipSRConfig
from zipsr_mlx.optim._compiled_trainer import (
    _clip_and_scale_grads,
    _clip_grads_only,
    _resolve_next_lr,
    _resolve_split_stages,
)
from zipsr_mlx.optim._emb_lazy_ops import (
    LazyEmbCoastSchedule,
    _exact_coast_step_fp64,
    dedup_and_segment_sum_rows,
    step_emb_rowv_lazy_cpu_ref,
)
from zipsr_mlx.optim.mlx_optimizer import ZipSRAdamWMLX


def test_lazy_emb_coast_schedule_s0_guard_and_large_step_no_overflow() -> None:
    """Verify s == 0 yields alpha_coast=0.0 (no 0/0 NaN) and dt > W_sat stays finite."""
    cfg = ZipSRConfig(learning_rate=1e-3, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01)
    sched = LazyEmbCoastSchedule(cfg, w_sat=256)
    for t in range(1, 400):
        sched.advance_step(1e-3 * (0.999**t))

    d_wd0, alpha0, b1p0, b2p0 = sched.coast_factors(0, 200)
    assert math.isfinite(d_wd0) and 0.0 < d_wd0 < 1.0
    assert alpha0 == 0.0 and b1p0 == 0.0 and b2p0 == 0.0

    # Compare re-anchored window formula against direct step-by-step FP64 unrolling.
    w0 = np.array([0.25, -0.5, 1.0, -0.125], dtype=np.float32)
    m0 = np.array([0.1, -0.2, 0.05, 0.3], dtype=np.float32)
    v0 = 0.04
    s, t_end = 5, 350
    w_o1, m_o1, v_o1 = _exact_coast_step_fp64(w0, m0, v0, s, t_end, sched)
    w_ref = w0.astype(np.float64).copy()
    m_ref = m0.astype(np.float64).copy()
    v_ref = float(v0)
    bc2_s = 1.0 - (cfg.beta2**s)
    v_tilde = math.sqrt(v0 / bc2_s) + cfg.eps
    for j in range(s + 1, t_end + 1):
        lr_j = sched.lr_hist[j]
        bc1_j = 1.0 - (cfg.beta1**j)
        m_ref *= cfg.beta1
        v_ref *= cfg.beta2
        w_ref = w_ref * (1.0 - lr_j * cfg.weight_decay) - lr_j * (m_ref / bc1_j) / v_tilde
    assert np.allclose(w_o1, w_ref, rtol=1e-5, atol=1e-6)
    assert np.allclose(m_o1, m_ref, rtol=1e-5, atol=1e-7)
    assert math.isclose(v_o1, v_ref, rel_tol=1e-6, abs_tol=1e-12)
    assert np.all(np.isfinite(w_o1))


def test_lazy_emb_dedup_determinism_and_oob_fail_closed(mlx_cpu_backend: object) -> None:
    """Assert permutation-invariant ascending unique+segment_sum and fail-closed OOB rejection."""
    mx = mlx_cpu_backend.mx  # type: ignore[attr-defined]
    ids_a = np.array([7, 2, 7, 5, 2, 7], dtype=np.int64)
    g_a = np.array(
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [-1.0, 0.5], [2.0, -1.0], [0.5, 1.5]],
        dtype=np.float32,
    )
    perm = np.array([5, 3, 0, 4, 1, 2])
    ua, ga = dedup_and_segment_sum_rows(ids_a, g_a, 16, mx)
    ub, gb = dedup_and_segment_sum_rows(ids_a[perm], g_a[perm], 16, mx)
    assert np.array_equal(ua.as_numpy(), np.array([2, 5, 7], dtype=np.uint32))
    assert np.array_equal(ua.as_numpy(), ub.as_numpy())
    assert np.allclose(ga.as_numpy(), gb.as_numpy(), atol=0.0)

    with pytest.raises(ValueError, match="out of bounds"):
        dedup_and_segment_sum_rows(np.array([0, 16]), np.zeros((2, 2), np.float32), 16, mx)
    with pytest.raises(ValueError, match="out of bounds"):
        dedup_and_segment_sum_rows(np.array([-1, 0]), np.zeros((2, 2), np.float32), 16, mx)


def test_lazy_emb_cpu_ref_awaken_and_sleep_isolation() -> None:
    """Verify sleeping rows remain untouched until awakened and s==0 produces zero NaNs."""
    cfg = ZipSRConfig(
        learning_rate=1e-3,
        weight_decay=0.01,
        emb_state_mode="lazy_row_v_int8_m",
        emb_rowv_min_vocab=1,
    )
    sched = LazyEmbCoastSchedule(cfg)
    for _ in range(5):
        sched.advance_step(1e-3)
    p = np.full((8, 128), 0x3C00, dtype=np.uint16)
    vr = np.zeros(8, dtype=np.float32)
    mq = np.zeros((8, 128), dtype=np.int8)
    ms = np.zeros((8, 1), dtype=np.float32)
    ls = np.zeros(8, dtype=np.uint32)
    g = np.ones((2, 128), dtype=np.float32) * 0.25
    p2, vr2, mq2, ms2, ls2 = step_emb_rowv_lazy_cpu_ref(
        p, vr, mq, ms, ls, np.array([3, 3]), g, step=5, schedule=sched, cfg=cfg
    )
    assert int(ls2[3]) == 5 and int(ls2[0]) == 0
    assert np.array_equal(p2[0], p[0])
    assert np.all(np.isfinite(vr2)) and np.all(np.isfinite(ms2))
    assert not np.array_equal(p2[3], p[3])


def test_compiled_trainer_split_graph_cpu_backend(mlx_cpu_backend: object) -> None:
    """Exercise make_compiled_trainer and step_layer_group on NumPy CPU backend."""
    mx = mlx_cpu_backend.mx  # type: ignore[attr-defined]
    opt = ZipSRAdamWMLX(learning_rate=lambda s: 1e-3 / (1.0 + 0.01 * s), emb_state_mode="fp32")
    params = {"w": mx.array(np.ones((128,), dtype=np.float32), dtype=mx.bfloat16)}
    assert opt.config.emb_state_mode == "fp32"
    opt.init(params)
    upd = opt.step_layer_group(
        params,
        {"w": mx.array(np.ones((128,), dtype=np.float32) * 0.1, dtype=mx.bfloat16)},
        lr=1e-3,
        step=1,
        max_rms=0.5,
    )
    assert "w" in upd and upd["w"].shape == (128,)


def test_compiled_trainer_split_routing_and_zero_based_lr(mlx_cpu_backend: object) -> None:
    """Verify auto split_stages routing, 0-based LR alignment, and clip-only fast path."""
    mx = mlx_cpu_backend.mx  # type: ignore[attr-defined]
    assert _resolve_split_stages("auto", None, None) is False
    assert _resolve_split_stages("auto", 1.0, None) is True
    assert _resolve_split_stages("auto", None, 2.0) is True
    assert _resolve_split_stages(True, None, None) is True
    assert _resolve_split_stages(False, 1.0, None) is False
    with pytest.raises(ValueError, match="split_stages"):
        _resolve_split_stages("invalid", None, None)  # type: ignore[arg-type]

    def _sched(s: object) -> float:
        sv = int(s.item()) if hasattr(s, "item") else int(s)  # type: ignore[arg-type]
        return 1e-3 * (0.5**sv)

    opt = ZipSRAdamWMLX(learning_rate=_sched, emb_state_mode="fp32")
    assert math.isclose(_resolve_next_lr(opt, 0, None, mx), 1e-3, rel_tol=1e-6)
    assert math.isclose(_resolve_next_lr(opt, 1, None, mx), 5e-4, rel_tol=1e-6)
    params = {"w": mx.array(np.ones((128,), dtype=np.float32), dtype=mx.bfloat16)}
    grads = {"w": mx.array(np.full((128,), 0.25, dtype=np.float32), dtype=mx.float32)}
    opt.init(params)
    opt.apply_gradients(grads, params)
    assert math.isclose(float(opt.learning_rate.item()), 1e-3, rel_tol=1e-6)
    assert int(opt.step.item()) == 1

    mn = mx.array(0.5, mx.float32)
    one = mx.array(1.0, mx.float32)
    g_a, gn_a = _clip_grads_only(grads, mn, mx)
    g_b, gn_b = _clip_and_scale_grads(grads, one, mn, mx)
    assert np.allclose(g_a["w"].as_numpy(), g_b["w"].as_numpy(), atol=0.0)
    assert np.allclose(gn_a.as_numpy(), gn_b.as_numpy(), atol=0.0)
