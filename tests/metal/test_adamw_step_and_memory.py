# Copyright 2026 A2O Labs (Apache-2.0).
"""Live Apple Silicon end-to-end ZipSRAdamW convergence and memory-summary tests."""

from __future__ import annotations

import math

import pytest

from zipsr_mlx.kernels.metal_dispatch import metal_kernels_available
from zipsr_mlx.optim.adamw import ZipSRAdamW

pytestmark = [
    pytest.mark.metal,
    pytest.mark.skipif(not metal_kernels_available(), reason="Apple Silicon MLX Metal required"),
]


def test_adamw_hybrid_step_converges_without_nans() -> None:
    """Confirm ZipSRAdamW routes 2D trunk to 4-bit and norms to FP32 while converging."""
    import mlx.core as mx
    import mlx.nn as nn

    mx.random.seed(42)
    model = nn.Sequential(nn.Linear(256, 256, bias=False), nn.LayerNorm(256))
    model.update(
        {
            "layers": [
                {"weight": model.layers[0].weight.astype(mx.bfloat16)},
                {"weight": model.layers[1].weight, "bias": model.layers[1].bias},
            ]
        }
    )
    mx.eval(model.parameters())
    target = mx.random.normal((4, 256))
    x = mx.random.normal((4, 256)).astype(mx.bfloat16)
    loss_and_grad = nn.value_and_grad(
        model, lambda m, inp: mx.mean((m(inp).astype(mx.float32) - target) ** 2)
    )
    opt = ZipSRAdamW(learning_rate=lambda s: 5e-3 if s <= 10 else 2e-3)
    losses = []
    for _ in range(25):
        loss, grads = loss_and_grad(model, x)
        mx.eval(loss, grads)
        val = float(loss.item())
        assert math.isfinite(val)
        losses.append(val)
        opt.step_model(model, grads)
    summary = opt.memory_summary()
    assert summary["zipsr_tensors"] == 1
    assert summary["fp32_island_tensors"] == 2
    assert losses[-1] < losses[0]
