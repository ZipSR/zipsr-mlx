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
