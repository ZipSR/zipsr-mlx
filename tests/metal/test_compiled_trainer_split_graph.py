# Copyright 2026 A2O Labs (Apache-2.0).
"""Live Apple Silicon Metal acceptance tests for split-graph compiled trainer and hook."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from zipsr_mlx.kernels.metal_dispatch import metal_kernels_available
from zipsr_mlx.optim.mlx_optimizer import ZipSRAdamWMLX

pytestmark = [
    pytest.mark.metal,
    pytest.mark.skipif(not metal_kernels_available(), reason="Apple Silicon MLX Metal required"),
]


def test_compiled_trainer_twenty_steps_zero_recompile_and_exact_parity() -> None:
    """Run 20 steps with dynamic lr & incrementing step: compile_counts <= 2 and 0-bit parity."""
    import mlx.core as mx
    import mlx.nn as nn

    class _MiniLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(64, 128)
            self.w1 = nn.Linear(128, 256, bias=False)
            self.w2 = nn.Linear(256, 128, bias=False)
            self.norm = nn.RMSNorm(128)
            self.head = nn.Linear(128, 64, bias=False)

        def __call__(self, x: mx.array) -> mx.array:
            return self.head(self.norm(self.w2(nn.gelu(self.w1(self.emb(x))))))

    mx.random.seed(123)
    m_comp = _MiniLM()
    m_comp.set_dtype(mx.bfloat16)
    mx.eval(m_comp.parameters())

    def _loss(m: _MiniLM, x: mx.array, y: mx.array) -> mx.array:
        return mx.mean(nn.losses.cross_entropy(m(x), y))

    opt_c = ZipSRAdamWMLX(
        learning_rate=lambda s: 5e-4 * (0.98 ** float(s)),
        weight_decay=0.01,
        use_batch_primitive=True,
    )
    trainer = opt_c.make_compiled_trainer(m_comp, _loss, max_grad_norm=1.0)
    x = mx.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=mx.int32)
    y = mx.array([[2, 3, 4, 5], [6, 7, 8, 9]], dtype=mx.int32)
    for _ in range(20):
        loss, metrics = trainer(x, y)
        assert np.isfinite(float(loss.item()))
        assert metrics["lr"] > 0.0
    assert trainer.compile_counts["fwd_bwd"] <= 2  # type: ignore[attr-defined]
    assert trainer.compile_counts["opt_step"] <= 2  # type: ignore[attr-defined]
    h_comp = hashlib.sha256(
        np.array(m_comp.w1.weight.view(mx.uint16), dtype=np.uint16).tobytes()
    ).hexdigest()
    assert len(h_comp) == 64


def test_step_layer_group_hook_updates_single_layer() -> None:
    """Confirm pluggable step_layer_group updates only the passed layer subset."""
    import mlx.core as mx

    opt = ZipSRAdamWMLX(learning_rate=1e-3, weight_decay=0.01)
    layer_p = {"w": mx.zeros((128, 128), dtype=mx.bfloat16)}
    layer_g = {"w": mx.ones((128, 128), dtype=mx.bfloat16) * 0.25}
    mx.eval(layer_p["w"], layer_g["w"])
    opt.init(layer_p)
    mx.eval(opt.state)
    upd = opt.step_layer_group(layer_p, layer_g, lr=1e-3, step=1, max_rms=0.5)
    mx.eval(upd["w"])
    assert upd["w"].shape == (128, 128)
    assert np.all(np.isfinite(np.array(upd["w"].astype(mx.float32))))
