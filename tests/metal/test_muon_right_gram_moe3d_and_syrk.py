# Copyright 2026 A2O Labs (Apache-2.0).
"""Live Metal acceptance tests for Muon right-Gram, 3D MoE, bf16_syrk, and Remez guard."""

from __future__ import annotations

import numpy as np
import pytest

from zipsr_mlx.kernels._ext_loader import try_load_cpp_extension
from zipsr_mlx.kernels.metal_dispatch import metal_kernels_available
from zipsr_mlx.optim._muon_moe3d import step_muon_moe3d_param
from zipsr_mlx.optim.muon import ZipSRMuonConfig, polar_express_ortho

pytestmark = [
    pytest.mark.metal,
    pytest.mark.skipif(not metal_kernels_available(), reason="Apple Silicon MLX Metal required"),
]


def test_bf16_syrk_bitwise_symmetry_and_tall_right_gram() -> None:
    """Verify zipsr_bf16_syrk produces bitwise symmetric Gram and matches matmul."""
    import mlx.core as mx

    ext = try_load_cpp_extension(strict=True, required_symbols=("zipsr_bf16_syrk",))
    assert ext is not None
    mx.random.seed(11)
    for m_dim, n_dim, tall in ((128, 256, False), (256, 128, True)):
        x = mx.random.normal((m_dim, n_dim)).astype(mx.bfloat16)
        dims = mx.array([1, m_dim, n_dim, 1 if tall else 0], dtype=mx.uint32)
        g_syrk = ext.zipsr_bf16_syrk(x, dims, tall=tall)
        mx.eval(g_syrk)
        g_u16 = np.array(g_syrk.view(mx.uint16), dtype=np.uint16)
        assert np.array_equal(g_u16, g_u16.T), f"syrk not bitwise symmetric for {(m_dim, n_dim)}"
        ref = mx.matmul(x.T, x) if tall else mx.matmul(x, x.T)
        mx.eval(ref)
        diff = np.max(
            np.abs(np.array(g_syrk.astype(mx.float32)) - np.array(ref.astype(mx.float32)))
        )
        assert diff < 0.5


def test_muon_tall_right_gram_and_smooth_knee_four_step() -> None:
    """Assert tall right-Gram ortho error <= 0.25 with four-step Smooth-Knee and no slicing."""
    import mlx.core as mx

    mx.random.seed(42)
    u = mx.random.normal((512, 256)).astype(mx.bfloat16)
    o4 = polar_express_ortho(u, variant="smooth_knee_8bit_1p02", steps=4, work_dtype="bfloat16")
    mx.eval(o4)
    o_np = np.array(o4.astype(mx.float32), dtype=np.float64)
    err = float(np.linalg.norm(o_np.T @ o_np - np.eye(256), ord=2))
    assert err <= 0.25
    with pytest.raises(ValueError, match="slicing 5-step Remez tables is forbidden"):
        polar_express_ortho(u, variant="smooth_knee_8bit_1p02", steps=3)


def test_muon_moe3d_inactive_experts_skip_pe() -> None:
    """Verify count_e == 0 experts strictly skip Polar Express (pure WD only) and zero .item()."""
    import mlx.core as mx

    ext = try_load_cpp_extension(strict=True, required_symbols=("zipsr_muon_indexed_writeback",))
    assert ext is not None
    cfg = ZipSRMuonConfig(learning_rate=0.05, weight_decay=0.1)
    p0 = mx.ones((4, 64, 128), dtype=mx.bfloat16)
    g0 = mx.zeros((4, 64, 128), dtype=mx.bfloat16)
    g_active = mx.random.normal((4, 64, 128)).astype(mx.bfloat16)
    # Only experts 0 and 2 are active; experts 1 and 3 must see pure weight decay only.
    counts = mx.array([3, 0, 5, 0], dtype=mx.int32)
    mx.eval(p0, g0, g_active, counts)
    p_new, mq_out, ms_out = step_muon_moe3d_param(
        "model.layers.0.mlp.experts.up_proj",
        p0,
        g_active,
        None,
        None,
        expert_counts=counts,
        cfg=cfg,
        step_bc=1,
        lr_f=0.05,
        mx=mx,
        ext=ext,
    )
    mx.eval(p_new, mq_out, ms_out)
    p_np = np.array(p_new.astype(mx.float32))
    # Inactive expert (1) should be close to 1.0 * (1 - 0.05 * 0.1) = 0.995 with BF16-SR noise <= 0.01.
    assert np.max(np.abs(p_np[1] - 0.995)) <= 0.02
    assert np.max(np.abs(p_np[3] - 0.995)) <= 0.02
    assert np.max(np.abs(p_np[0] - 0.995)) > 0.02


def test_muon_moe3d_streaming_peak_ratio_gate() -> None:
    """Verify bounded-expert 3D SwitchLinear streaming stays <= 1.50x peak/active."""
    import gc

    import mlx.core as mx

    ext = try_load_cpp_extension(strict=True, required_symbols=("zipsr_muon_indexed_writeback",))
    assert ext is not None
    cfg = ZipSRMuonConfig(
        learning_rate=0.02, weight_decay=0.05, polar_express_variant="smooth_knee_8bit_1p02"
    )
    e_cnt, d_out, d_in = 8, 512, 512
    p3 = mx.ones((e_cnt, d_out, d_in), mx.bfloat16) * mx.array(0.5, mx.bfloat16)
    g3 = mx.random.normal((e_cnt, d_out, d_in)).astype(mx.bfloat16) * mx.array(0.05, mx.bfloat16)
    counts = mx.array([10, 0, 5, 0, 8, 0, 3, 0], mx.int32)
    mq3 = mx.zeros((e_cnt, d_out, d_in), mx.int8)
    ms3 = mx.full((e_cnt, d_out, (d_in + 127) // 128), 127, mx.uint8)
    mx.eval(p3, g3, counts, mq3, ms3)
    gc.collect()
    mx.clear_cache()
    act_before = mx.get_active_memory()
    mx.reset_peak_memory()
    pb, mqb, msb = [p3], [mq3], [ms3]
    del p3, mq3, ms3
    p_new, mq_new, ms_new = step_muon_moe3d_param(
        "layers.0.mlp.experts.w1", pb.pop(), g3, mqb.pop(), msb.pop(),
        expert_counts=counts, cfg=cfg, step_bc=1, lr_f=0.02, mx=mx, ext=ext,
    )  # fmt: skip
    mx.eval(p_new, mq_new, ms_new)
    pk = max(mx.get_peak_memory(), mx.get_active_memory())
    ratio = pk / max(act_before, 1)
    assert ratio <= 1.50, f"moe3d (8,512,512) peak/active={ratio:.4f} > 1.50"
    exp_wd = 0.5 * (1.0 - 0.02 * 0.05)
    assert float(mx.max(mx.abs(p_new[1].astype(mx.float32) - exp_wd)).item()) <= 0.02


def test_bf16_syrk_batched_3d_and_arch_gen_metadata() -> None:
    """Verify batched 3D zipsr_bf16_syrk bitwise symmetry/parity and arch-gen probe."""
    import mlx.core as mx

    ext = try_load_cpp_extension(strict=True, required_symbols=("zipsr_bf16_syrk", "backend_info"))
    assert ext is not None
    info = ext.backend_info()
    assert int(info["metal_architecture_gen"]) >= 0
    mx.random.seed(23)
    for tall in (False, True):
        x = mx.random.normal((16, 512, 512)).astype(mx.bfloat16)
        dims = mx.array([16, 512, 512, 1 if tall else 0], dtype=mx.uint32)
        g = ext.zipsr_bf16_syrk(x, dims, tall=tall)
        mx.eval(g)
        g_u16 = np.array(g.view(mx.uint16), dtype=np.uint16)
        assert np.array_equal(g_u16, np.swapaxes(g_u16, -1, -2))
        xt = mx.swapaxes(x, -1, -2)
        ref = mx.matmul(xt, x) if tall else mx.matmul(x, xt)
        mx.eval(ref)
        diff = float(mx.max(mx.abs(g.astype(mx.float32) - ref.astype(mx.float32))).item())
        assert diff < 0.5


def test_moe3d_microbatch_64_peak_and_parity() -> None:
    """Verify (64,512,512) K=auto peak<=1.50x, WD<=0.002, and 0-bit mq/ms/inactive vs K=1."""
    import gc

    import mlx.core as mx

    ext = try_load_cpp_extension(strict=True, required_symbols=("zipsr_muon_indexed_writeback",))
    assert ext is not None
    cfg = ZipSRMuonConfig(
        learning_rate=0.02, weight_decay=0.05, polar_express_variant="smooth_knee_8bit_1p02"
    )
    e_cnt, d_out, d_in = 64, 512, 512
    mx.random.seed(31)
    g3 = mx.random.normal((e_cnt, d_out, d_in)).astype(mx.bfloat16) * mx.array(0.05, mx.bfloat16)
    counts = mx.array([5 if (i % 2 == 0) else 0 for i in range(e_cnt)], mx.int32)
    mx.eval(g3, counts)

    p_auto = mx.ones((e_cnt, d_out, d_in), mx.bfloat16) * mx.array(0.5, mx.bfloat16)
    mq_auto = mx.zeros((e_cnt, d_out, d_in), mx.int8)
    ms_auto = mx.full((e_cnt, d_out, (d_in + 127) // 128), 127, mx.uint8)
    mx.eval(p_auto, mq_auto, ms_auto)
    gc.collect()
    mx.clear_cache()
    act_before = mx.get_active_memory()
    mx.reset_peak_memory()
    pb, mqb, msb = [p_auto], [mq_auto], [ms_auto]
    del p_auto, mq_auto, ms_auto
    pa, mqa, msa = step_muon_moe3d_param(
        "layers.0.mlp.experts.w1", pb.pop(), g3, mqb.pop(), msb.pop(),
        expert_counts=counts, cfg=cfg, step_bc=1, lr_f=0.02, mx=mx, ext=ext,
        expert_chunk_size="auto",
    )  # fmt: skip
    mx.eval(pa, mqa, msa)
    ratio = max(mx.get_peak_memory(), mx.get_active_memory()) / max(act_before, 1)
    assert ratio <= 1.50, f"moe3d (64,512,512) peak/active={ratio:.4f} > 1.50"
    exp_wd = 0.5 * (1.0 - 0.02 * 0.05)
    assert float(mx.max(mx.abs(pa[1].astype(mx.float32) - exp_wd)).item()) <= 0.002

    p_r = mx.ones((e_cnt, d_out, d_in), mx.bfloat16) * mx.array(0.5, mx.bfloat16)
    mq_r = mx.zeros((e_cnt, d_out, d_in), mx.int8)
    ms_r = mx.full((e_cnt, d_out, (d_in + 127) // 128), 127, mx.uint8)
    mx.eval(p_r, mq_r, ms_r)
    pr, mqr, msr = step_muon_moe3d_param(
        "layers.0.mlp.experts.w1", p_r, g3, mq_r, ms_r,
        expert_counts=counts, cfg=cfg, step_bc=1, lr_f=0.02, mx=mx, ext=ext,
        expert_chunk_size=1,
    )  # fmt: skip
    mx.eval(pr, mqr, msr)
    assert bool(mx.array_equal(mqa, mqr).item())
    assert bool(mx.array_equal(msa, msr).item())
    pa_u16 = np.array(pa.view(mx.uint16), dtype=np.uint16)
    pr_u16 = np.array(pr.view(mx.uint16), dtype=np.uint16)
    assert np.array_equal(pa_u16[1::2], pr_u16[1::2])
    act_diff = float(
        np.max(
            np.abs(np.array(pa.astype(mx.float32))[0::2] - np.array(pr.astype(mx.float32))[0::2])
        )
    )
    assert act_diff <= 0.01


def test_muon_windowed_vs_nondonated_wb_0bit_parity() -> None:
    """Verify donated windowed 3D writeback matches non-donated full fallback 0-bit."""
    import mlx.core as mx

    ext = try_load_cpp_extension(strict=True, required_symbols=("zipsr_muon_indexed_writeback",))
    assert ext is not None
    e_cnt, m_dim, n_dim = 8, 64, 64
    mx.random.seed(41)
    p_orig = mx.random.normal((e_cnt, m_dim, n_dim)).astype(mx.bfloat16)
    o_win = mx.random.normal((2, m_dim, n_dim)).astype(mx.bfloat16)
    slots = mx.array([-2, -2, 0, -1, 1, -2, -2, -2], dtype=mx.int32)
    dims = mx.array([e_cnt, m_dim * n_dim, e_cnt * m_dim * n_dim, 2, 3], dtype=mx.uint32)
    fparams = mx.array([0.995, 0.02], dtype=mx.float32)
    uparams = mx.array([42, 0, 1, 0, 1, 7], dtype=mx.uint32)
    mx.eval(p_orig, o_win, slots, dims, fparams, uparams)

    # Non-donated (p_orig kept alive -> forces full fallback kernel).
    out_full = ext.zipsr_muon_indexed_writeback(
        p_orig, o_win, slots, dims, fparams, uparams, bf16_ortho=True, win_start_e=2, win_count_e=3
    )
    mx.eval(out_full)
    # Donated copy (same bits, sole ref -> triggers windowed kernel).
    p_copy = mx.array(p_orig)
    mx.eval(p_copy)
    p_box = [p_copy]
    del p_copy
    out_win = ext.zipsr_muon_indexed_writeback(
        p_box.pop(),
        o_win,
        slots,
        dims,
        fparams,
        uparams,
        bf16_ortho=True,
        win_start_e=2,
        win_count_e=3,
    )
    mx.eval(out_win)
    assert np.array_equal(
        np.array(out_win.view(mx.uint16), dtype=np.uint16),
        np.array(out_full.view(mx.uint16), dtype=np.uint16),
    )
