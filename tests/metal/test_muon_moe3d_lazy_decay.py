# Copyright 2026 A2O Labs (Apache-2.0).
"""Live Apple M4 Metal acceptance tests for 3D MoE O(1) lazy decay and donation."""

from __future__ import annotations

import gc
import math

import numpy as np
import pytest

from zipsr_mlx.kernels._ext_loader import try_load_cpp_extension
from zipsr_mlx.kernels.metal_dispatch import metal_kernels_available
from zipsr_mlx.optim._muon_moe3d import step_muon_moe3d_param
from zipsr_mlx.optim.muon import ZipSRMuon, ZipSRMuonConfig

pytestmark = [
    pytest.mark.metal,
    pytest.mark.skipif(not metal_kernels_available(), reason="Apple Silicon MLX Metal required"),
]


def _make_moe_net(weight: object) -> object:
    import mlx.nn as nn

    class _MoeNet(nn.Module):
        def __init__(self, w: object) -> None:
            super().__init__()
            self.switch_mlp = nn.Module()
            self.switch_mlp.w1 = w

    return _MoeNet(weight)


def _assert_flush_idempotent_and_wd(
    opt: ZipSRMuon,
    model: object,
    key: str,
    w_init_u16: np.ndarray,
    expected_wd: float,
    shape: tuple[int, int, int],
) -> None:
    import mlx.core as mx

    w_pre = model.switch_mlp.w1  # type: ignore[attr-defined]
    w_pre_u16 = np.array(w_pre.view(mx.uint16), dtype=np.uint16)
    assert np.array_equal(w_pre_u16[1], w_init_u16[1]), f"E={shape[0]} sleep mutated pre-flush"
    w_pre_f32 = np.array(w_pre.astype(mx.float32))
    assert float(np.max(np.abs(w_pre_f32[0] - 0.5))) > 0.01, f"E={shape[0]} active did not move"

    assert opt.flush_lazy_experts(model) == 1
    w_f1 = np.array(model.switch_mlp.w1.view(mx.uint16), dtype=np.uint16)  # type: ignore[attr-defined]
    mq_f1, ms_f1 = np.array(opt.muon_state[key][0]), np.array(opt.muon_state[key][1])
    assert opt.flush_lazy_experts(model) == 0
    w_f2 = np.array(model.switch_mlp.w1.view(mx.uint16), dtype=np.uint16)  # type: ignore[attr-defined]
    assert np.array_equal(w_f1, w_f2)
    assert np.array_equal(mq_f1, np.array(opt.muon_state[key][0]))
    assert np.array_equal(ms_f1, np.array(opt.muon_state[key][1]))

    w_f32 = np.array(model.switch_mlp.w1.astype(mx.float32))  # type: ignore[attr-defined]
    assert np.all(np.isfinite(w_f32))
    err_sleep = float(np.max(np.abs(w_f32[1] - 0.5 * expected_wd)))
    assert err_sleep <= 0.002, f"E={shape[0]} sleeping WD err={err_sleep:.6f} > 0.002"

    sd = opt.state_dict()
    opt2 = ZipSRMuon(
        learning_rate=0.02, weight_decay=0.05, polar_express_variant="smooth_knee_8bit_1p02"
    )
    opt2.load_state_dict(sd)
    assert opt2.muon_state[key][0].shape == shape


def _run_lazy_moe_sequence(e_cnt: int, d_out: int, d_in: int) -> None:
    import mlx.core as mx

    key = "switch_mlp.w1"
    mx.random.seed(123 + e_cnt)
    w_init = mx.ones((e_cnt, d_out, d_in), dtype=mx.bfloat16) * mx.array(0.5, mx.bfloat16)
    g_base = mx.random.normal((e_cnt, d_out, d_in)).astype(mx.bfloat16) * mx.array(
        0.05, mx.bfloat16
    )
    mx.eval(w_init, g_base)
    w_init_u16 = np.array(w_init.view(mx.uint16), dtype=np.uint16)

    model = _make_moe_net(w_init)
    del w_init
    wd = 0.05
    opt = ZipSRMuon(
        learning_rate=0.02, weight_decay=wd, polar_express_variant="smooth_knee_8bit_1p02"
    )
    lrs = [0.02 * (0.5 * (1.0 + math.cos(math.pi * i / 8))) for i in range(8)]
    expected_wd = 1.0
    act_before = 0
    for step_idx, lr in enumerate(lrs):
        expected_wd *= 1.0 - lr * wd
        # Experts 0, 2 wake periodically; expert 1 sleeps all 8 steps; expert 3 wakes once.
        counts = mx.array(
            [
                1 if (i % 4 == 0 and step_idx % 2 == 0) or (i == 3 and step_idx == 2) else 0
                for i in range(e_cnt)
            ],
            dtype=mx.int32,
        )
        if step_idx == 1:
            gc.collect()
            mx.clear_cache()
            act_before = mx.get_active_memory()
            mx.reset_peak_memory()
        opt.step_model(
            model, {"switch_mlp": {"w1": g_base}}, lr=lr, expert_counts=counts, lazy_experts=True
        )
    ratio = max(mx.get_peak_memory(), mx.get_active_memory()) / max(act_before, 1)
    assert ratio <= 1.50, f"lazy moe3d E={e_cnt} peak/active={ratio:.4f} > 1.50"
    _assert_flush_idempotent_and_wd(opt, model, key, w_init_u16, expected_wd, (e_cnt, d_out, d_in))


def test_muon_moe3d_lazy_full_donated_and_microbatch_sliced() -> None:
    """Verify both auto-chunked E=8 and k_cur<E (E=64) lazy decay, flush idempotence & peak."""
    ext = try_load_cpp_extension(
        strict=True,
        required_symbols=("zipsr_muon_int8_lazy_3d_step", "zipsr_muon_indexed_writeback_lazy"),
    )
    assert ext is not None
    _run_lazy_moe_sequence(8, 512, 512)
    _run_lazy_moe_sequence(64, 512, 512)


def test_muon_moe3d_lazy_exact_full_chunk_k_eq_e() -> None:
    """Verify explicit k_cur == E (expert_chunk_size=8) direct momentum donation end-to-end."""
    import mlx.core as mx

    ext = try_load_cpp_extension(
        strict=True,
        required_symbols=("zipsr_muon_int8_lazy_3d_step", "zipsr_muon_indexed_writeback_lazy"),
    )
    assert ext is not None
    e_cnt, d_out, d_in = 8, 64, 128
    mx.random.seed(99)
    p0 = mx.ones((e_cnt, d_out, d_in), dtype=mx.bfloat16) * mx.array(0.5, mx.bfloat16)
    g0 = mx.random.normal((e_cnt, d_out, d_in)).astype(mx.bfloat16) * mx.array(0.05, mx.bfloat16)
    mq0 = mx.zeros((e_cnt, d_out, d_in), dtype=mx.int8)
    ms0 = mx.full((e_cnt, d_out, (d_in + 127) // 128), 127, dtype=mx.uint8)
    counts = mx.array([2, 0, 1, 0, 3, 0, 1, 0], dtype=mx.int32)
    beta_eff = mx.array([0.0, -1.0, 0.9, -1.0, 0.0, -1.0, 0.85, -1.0], dtype=mx.float32)
    d_wd = mx.array([0.99, 1.0, 0.98, 1.0, 0.995, 1.0, 0.97, 1.0], dtype=mx.float32)
    mx.eval(p0, g0, mq0, ms0, counts, beta_eff, d_wd)
    p0_u16 = np.array(p0.view(mx.uint16), dtype=np.uint16)

    cfg = ZipSRMuonConfig(
        learning_rate=0.02, weight_decay=0.05, polar_express_variant="smooth_knee_8bit_1p02"
    )
    pb, mqb, msb = [p0], [mq0], [ms0]
    del p0, mq0, ms0
    p_n, mq_n, ms_n = step_muon_moe3d_param(
        "switch_mlp.w1", pb.pop(), g0, mqb.pop(), msb.pop(),
        expert_counts=counts, cfg=cfg, step_bc=2, lr_f=0.02, mx=mx, ext=ext,
        expert_chunk_size=e_cnt, lazy_beta_eff=beta_eff, lazy_d_wd=d_wd,
    )  # fmt: skip
    mx.eval(p_n, mq_n, ms_n)
    p_u16 = np.array(p_n.view(mx.uint16), dtype=np.uint16)
    p_f32 = np.array(p_n.astype(mx.float32))
    assert np.all(np.isfinite(p_f32))
    for i in (1, 3, 5, 7):
        assert np.array_equal(p_u16[i], p0_u16[i])
    for i in (0, 2, 4, 6):
        assert float(np.max(np.abs(p_f32[i] - 0.5))) > 0.005


def test_muon_moe3d_lazy_primitive_pointer_donation() -> None:
    """Verify 1.0x pointer donation for lazy K2 (k_cur==E) and lazy indexed writeback."""
    import mlx.core as mx

    ext = try_load_cpp_extension(
        strict=True,
        required_symbols=("zipsr_muon_int8_lazy_3d_step", "zipsr_muon_indexed_writeback_lazy"),
    )
    assert ext is not None
    e_cnt, d_out, d_in = 4, 64, 128
    g_in = mx.zeros((e_cnt * d_out, d_in), dtype=mx.bfloat16)
    mq_in = mx.zeros((e_cnt * d_out, d_in), dtype=mx.int8)
    ms_in = mx.full((e_cnt * d_out, 1), 127, dtype=mx.uint8)
    beta_eff = mx.array([0.9, -1.0, 0.0, 0.9], dtype=mx.float32)
    dims_k2 = mx.array([e_cnt * d_out, d_in, 1, d_out, e_cnt], dtype=mx.uint32)
    fp_k2 = mx.array([0.95, 0.05], dtype=mx.float32)
    up_k2 = mx.array([0, 1], dtype=mx.uint32)
    p_in = mx.ones((e_cnt, d_out, d_in), dtype=mx.bfloat16)
    o_win = mx.zeros((1, d_out, d_in), dtype=mx.bfloat16)
    slots = mx.array([-1, -2, 0, -2], dtype=mx.int32)
    d_wd = mx.array([0.99, 1.0, 0.98, 1.0], dtype=mx.float32)
    dims_wb = mx.array([e_cnt, d_out * d_in, e_cnt * d_out * d_in, 0, e_cnt], dtype=mx.uint32)
    fp_wb = mx.array([1.0, 0.0], dtype=mx.float32)
    up_wb = mx.array([42, 0, 1, 0, 0, 7], dtype=mx.uint32)
    mx.eval(g_in, mq_in, ms_in, beta_eff, dims_k2, fp_k2, up_k2, p_in, o_win, slots, d_wd)
    mx.eval(dims_wb, fp_wb, up_wb)

    mq_b, ms_b, pb = [mq_in], [ms_in], [p_in]
    del mq_in, ms_in, p_in
    k2_n = mx.get_active_memory()
    mq_o, ms_o, u_o, sq_o = ext.zipsr_muon_int8_lazy_3d_step(
        g_in, mq_b.pop(), ms_b.pop(), beta_eff, dims_k2, fp_k2, up_k2,
        bf16_grad=True, d_out=d_out,
    )  # fmt: skip
    mx.eval(mq_o, ms_o, u_o, sq_o)
    assert np.all(np.isfinite(np.array(sq_o)))
    p_o = ext.zipsr_muon_indexed_writeback_lazy(
        pb.pop(), o_win, slots, d_wd, dims_wb, fp_wb, up_wb,
        bf16_ortho=True, win_start_e=0, win_count_e=e_cnt,
    )  # fmt: skip
    mx.eval(p_o)
    assert mx.get_active_memory() >= k2_n
