# Copyright 2026 A2O Labs (Apache-2.0).
"""Live Apple Silicon M4 Metal tests for ZipSRAdamWMLX (mx.compile), 4/4 kernels, and 16 KiB mmap."""

from __future__ import annotations

import functools
import tempfile
from pathlib import Path

import numpy as np
import pytest

from zipsr_mlx.core.oracle import step_adamw_bf16g_cpu_ref, step_adamw_cpu_ref
from zipsr_mlx.core.policy import ZipSRConfig, compute_step_scalars
from zipsr_mlx.kernels.metal_dispatch import launch_adamw_block128, metal_kernels_available
from zipsr_mlx.optim.checkpoint_io import load_aligned_safetensors_mmap, save_aligned_safetensors
from zipsr_mlx.optim.mlx_optimizer import ZipSRAdamWMLX

pytestmark = [
    pytest.mark.metal,
    pytest.mark.skipif(not metal_kernels_available(), reason="Apple Silicon MLX Metal required"),
]


def test_metal_zipsr_adamw_mlx_is_optimizer_subclass_and_compiles_shapeless() -> None:
    """Verify ZipSRAdamWMLX inherits mlx.optimizers.Optimizer and compiles with 0 retraces."""
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    assert issubclass(ZipSRAdamWMLX, optim.Optimizer)

    class _TinyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w1 = nn.Linear(128, 128, bias=False)
            self.norm = nn.LayerNorm(128)
            self.w2 = nn.Linear(128, 128, bias=False)

        def __call__(self, x: mx.array) -> mx.array:
            return self.w2(self.norm(self.w1(x)))

    mx.random.seed(2026)
    model = _TinyNet()
    model.update(
        {
            "w1": {"weight": model.w1.weight.astype(mx.bfloat16)},
            "w2": {"weight": model.w2.weight.astype(mx.bfloat16)},
        }
    )
    mx.eval(model.parameters())

    opt = ZipSRAdamWMLX(learning_rate=2e-3, weight_decay=0.01, seed=42, use_batch_primitive=True)
    assert opt.using_cpp_extension is True
    opt.init(model.trainable_parameters())
    assert isinstance(opt, optim.Optimizer)
    assert set(opt.state["w1"]["weight"].keys()) == {"mq", "ms", "vq", "vs"}
    assert set(opt.state["norm"]["weight"].keys()) == {"w32", "m32", "v32"}

    loss_and_grad = nn.value_and_grad(
        model, lambda m, inp, tgt: mx.mean((m(inp).astype(mx.float32) - tgt) ** 2)
    )
    state = [model.state, opt.state]
    trace_count = {"n": 0}
    # C++ Primitive implements output_shapes() for shapeless=True; MLX's built-in CustomKernel
    # fallback does not implement output_shapes(), so fallback uses shaped mx.compile matching
    # mlx_lm.tuner.trainer.
    use_shapeless = opt.using_cpp_extension

    @functools.partial(mx.compile, inputs=state, outputs=state, shapeless=use_shapeless)
    def _compiled_step(inp: mx.array, tgt: mx.array) -> mx.array:
        trace_count["n"] += 1
        loss, grads = loss_and_grad(model, inp, tgt)
        opt.update(model, grads)
        return loss

    x = mx.random.normal((4, 128)).astype(mx.bfloat16)
    target = mx.random.normal((4, 128))
    mx.eval(x, target)

    losses = []
    for _ in range(10):
        loss = _compiled_step(x, target)
        mx.eval(loss, state)
        losses.append(float(loss.item()))

    assert trace_count["n"] == 1, f"Expected 0 retraces across 10 steps, got {trace_count['n']}"
    assert all(np.isfinite(losses))
    assert losses[-1] < losses[0]
    assert int(opt.step.item()) == 10


def test_metal_kernel3_bc_u3_cold_and_bf16g_cautious_cap_zero_bit_parity() -> None:
    """Verify [BC-U3-MLX-COLD] s_red_phi/s_cold_u and bf16g + cautious_max_scale=4.0 match 0-bit."""
    import mlx.core as mx

    rng = np.random.default_rng(20261227)
    p0 = (rng.standard_normal(256).astype(np.float32).view(np.uint32) >> np.uint32(16)).astype(
        np.uint16
    )
    g_u16 = (rng.standard_normal(256).astype(np.float32).view(np.uint32) >> np.uint32(16)).astype(
        np.uint16
    )
    # Block 0 cold (all zero grad), Block 1 sparse cautious active.
    g_u16[:128] = 0
    z_q = np.zeros(128, dtype=np.uint8)
    z_s = np.zeros(2, dtype=np.float32)

    for cap in (None, 4.0):
        cfg = ZipSRConfig(learning_rate=1e-3, weight_decay=0.0, cautious_max_scale=cap, seed=77)
        ref_bf16 = step_adamw_bf16g_cpu_ref(p0, g_u16, z_q, z_s, z_q, z_s, step=1, cfg=cfg)
        out_bf16 = launch_adamw_block128(
            mx.array(p0),
            mx.array(g_u16).view(mx.bfloat16),
            (mx.array(z_q), mx.array(z_s), mx.array(z_q), mx.array(z_s)),
            numel=256,
            scalars=compute_step_scalars(cfg, step=1),
            seed=77,
            step=1,
            is_first=True,
            cfg=cfg,
        )
        mx.eval(*out_bf16)
        dtypes = (np.uint16, np.uint8, np.float32, np.uint8, np.float32)
        for got_mx, ref_np, dt in zip(out_bf16, ref_bf16, dtypes, strict=True):
            assert np.array_equal(np.array(got_mx, dtype=dt), ref_np)

        g_f32 = (g_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
        ref_f32 = step_adamw_cpu_ref(p0, g_f32, z_q, z_s, z_q, z_s, step=1, cfg=cfg)
        out_f32 = launch_adamw_block128(
            mx.array(p0),
            mx.array(g_f32),
            (mx.array(z_q), mx.array(z_s), mx.array(z_q), mx.array(z_s)),
            numel=256,
            scalars=compute_step_scalars(cfg, step=1),
            seed=77,
            step=1,
            is_first=True,
            cfg=cfg,
        )
        mx.eval(*out_f32)
        for got_mx, ref_np, dt in zip(out_f32, ref_f32, dtypes, strict=True):
            assert np.array_equal(np.array(got_mx, dtype=dt), ref_np)


def test_metal_16kib_aligned_checkpoint_mmap_roundtrip() -> None:
    """Verify 256B/16KiB aligned safetensors mmap roundtrip on live Apple Silicon macOS."""
    with tempfile.TemporaryDirectory(prefix="zipsr_m4_ckpt_") as td:
        shard = Path(td) / "state.safetensors"
        payload = {
            "trunk.mq": np.arange(128, dtype=np.uint8),
            "trunk.ms": np.linspace(0.1, 1.0, 4, dtype=np.float32),
        }
        info = save_aligned_safetensors(shard, payload, align_bytes=256, shard_pad_bytes=16384)
        assert info["file_size"] % 16384 == 0
        with load_aligned_safetensors_mmap(shard) as ckpt:
            for k, v in payload.items():
                assert ckpt.tensor_offsets[k] % 256 == 0
                assert np.array_equal(ckpt.tensors[k], v)


def test_metal_shared_view_refuses_inplace_donation() -> None:
    """Verify THM-ALIAS-1: shared caller view prevents in-place buffer mutation."""
    import mlx.core as mx

    opt = ZipSRAdamWMLX(learning_rate=1e-3, weight_decay=0.0, seed=42)
    assert opt.using_cpp_extension is True
    p = mx.zeros((16, 16), dtype=mx.bfloat16)
    alias_ref = p  # Extra caller refcount (> 1) must block donation.
    g = mx.ones((16, 16), dtype=mx.bfloat16) * 0.01
    st: dict[str, mx.array] = {}
    mx.eval(p, g)
    out = opt.apply_single(g, p, st)
    mx.eval(out)
    assert np.all(np.array(alias_ref.astype(mx.float32)) == 0.0)
    assert not np.all(np.array(out.astype(mx.float32)) == 0.0)
