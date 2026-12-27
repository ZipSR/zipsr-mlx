# Copyright 2026 A2O Labs (Apache-2.0).
"""Live Apple Silicon Metal smoke tests for smooth_knee 8-bit/6-bit Polar Express."""

from __future__ import annotations

import numpy as np
import pytest

from zipsr_mlx.kernels.metal_dispatch import metal_kernels_available
from zipsr_mlx.optim.muon import ZipSRMuon, polar_express_ortho

pytestmark = [
    pytest.mark.metal,
    pytest.mark.skipif(not metal_kernels_available(), reason="Apple Silicon MLX Metal required"),
]


def test_metal_smooth_knee_polar_express_shapes_and_guards() -> None:
    """Verify smooth_knee 8-bit/6-bit PE on square/wide/tall BF16 tensors and reject 4-bit/FP16."""
    import mlx.core as mx

    for shape in ((64, 64), (48, 96), (96, 48)):
        u = mx.random.normal(shape).astype(mx.bfloat16)
        o_base = polar_express_ortho(u, variant="nanochat_prebaked_1p02")
        o_8 = polar_express_ortho(u, variant="smooth_knee_8bit_1p02")
        o_6 = polar_express_ortho(u, variant="smooth_knee_6bit_1p02")
        mx.eval(o_base, o_8, o_6)
        a_base = np.array(o_base.astype(mx.float32))
        a_8 = np.array(o_8.astype(mx.float32))
        a_6 = np.array(o_6.astype(mx.float32))
        assert a_8.shape == shape and a_6.shape == shape
        assert np.isfinite(a_8).all() and np.isfinite(a_6).all()
        assert not np.array_equal(a_8, a_base)
        assert not np.array_equal(a_6, a_base)
        assert not np.array_equal(a_8, a_6)

    with pytest.raises(ValueError, match="variant"):
        polar_express_ortho(mx.ones((16, 16), dtype=mx.bfloat16), variant="smooth_knee_4bit_1p02")
    with pytest.raises(ValueError, match="float16"):
        polar_express_ortho(mx.ones((16, 16), dtype=mx.float16), variant="smooth_knee_8bit_1p02")


def test_metal_zipsr_muon_smooth_knee_8bit_step_smoke() -> None:
    """Run a 2-step Metal ZipSRMuon smoke with polar_express_variant='smooth_knee_8bit_1p02'."""
    import mlx.core as mx
    import mlx.nn as nn

    class _TinyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(64, 128)
            self.proj = nn.Linear(128, 128, bias=False)
            self.lm_head = nn.Linear(128, 64, bias=False)

        def __call__(self, x: mx.array) -> mx.array:
            return self.lm_head(self.proj(self.emb(x)))

    model = _TinyNet()
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    opt = ZipSRMuon(
        learning_rate=0.02,
        polar_express_variant="smooth_knee_8bit_1p02",
        use_normuon=True,
        cwd_2d_only=True,
    )
    x = mx.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=mx.int32)
    y = mx.array([[2, 3, 4, 5], [6, 7, 8, 9]], dtype=mx.int32)
    loss_fn = nn.value_and_grad(
        model, lambda m, inp, tgt: mx.mean(nn.losses.cross_entropy(m(inp), tgt))
    )
    losses = []
    for _ in range(2):
        loss, grads = loss_fn(model, x, y)
        opt.step_model(model, grads)
        losses.append(float(loss.item()))
    assert len(losses) == 2 and all(np.isfinite(losses))
    assert sorted(opt.muon_state.keys()) == ["proj.weight"]
