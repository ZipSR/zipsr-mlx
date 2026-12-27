# Copyright 2026 A2O Labs (Apache-2.0).
"""Live Apple Silicon end-to-end ZipSRAdamW convergence and memory-summary tests."""

from __future__ import annotations

import gc
import math

import numpy as np
import pytest

from zipsr_mlx.core.oracle import step_adamw_cpu_ref
from zipsr_mlx.core.policy import ZipSRConfig, compute_step_scalars
from zipsr_mlx.kernels.metal_dispatch import (
    build_adamw_dims_seed_flags,
    build_adamw_fparams,
    build_adamw_step_u,
    launch_adamw_block128,
    metal_kernels_available,
)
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


def test_metal_chunk_eval_and_consume_grads_zero_ulp_parity() -> None:
    """Verify eval_chunk_size=1 vs 8 and consume_grads=False vs True are 0-ULP identical."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    class _MiniBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(256, 128)
            self.layers = [nn.Linear(128, 128, bias=False) for _ in range(10)]
            self.norms = [nn.LayerNorm(128) for _ in range(4)]

        def __call__(self, idx: mx.array) -> mx.array:
            h = self.embed_tokens(idx)
            for i, lin in enumerate(self.layers):
                h = lin(h)
                if i < len(self.norms):
                    h = self.norms[i](h)
            return h

    def _build() -> _MiniBlock:
        mx.random.seed(2026)
        m = _MiniBlock()
        m.update(
            {
                "embed_tokens": {"weight": m.embed_tokens.weight.astype(mx.bfloat16)},
                "layers": [{"weight": layer.weight.astype(mx.bfloat16)} for layer in m.layers],
            }
        )
        mx.eval(m.parameters())
        return m

    mx.random.seed(7)
    x_idx = mx.array([[1, 5, 9, 13]], dtype=mx.int32)
    target = mx.random.normal((1, 4, 128))
    mx.eval(x_idx, target)

    def _run_cfg(chunk_k: int, consume: bool) -> tuple[_MiniBlock, ZipSRAdamW]:
        m = _build()
        opt = ZipSRAdamW(learning_rate=1e-3, seed=42, eval_chunk_size=chunk_k)
        loss_and_grad = nn.value_and_grad(
            m, lambda mod, inp: mx.mean((mod(inp).astype(mx.float32) - target) ** 2)
        )
        for _ in range(3):
            loss, grads = loss_and_grad(m, x_idx)
            mx.eval(loss, grads)
            opt.step_model(m, grads, consume_grads=consume)
            if consume:
                assert tree_flatten(grads) == []
            else:
                assert len(tree_flatten(grads)) > 0
        return m, opt

    m_ref, opt_ref = _run_cfg(1, False)
    m_k8, opt_k8 = _run_cfg(8, False)
    m_cg, opt_cg = _run_cfg(8, True)

    ref_p = dict(tree_flatten(m_ref.trainable_parameters()))
    for m_cmp, opt_cmp in ((m_k8, opt_k8), (m_cg, opt_cg)):
        cmp_p = dict(tree_flatten(m_cmp.trainable_parameters()))
        assert set(ref_p) == set(cmp_p)
        for k in ref_p:
            if ref_p[k].dtype == mx.bfloat16:
                a = np.array(ref_p[k].view(mx.uint16), dtype=np.uint16)
                b = np.array(cmp_p[k].view(mx.uint16), dtype=np.uint16)
                assert np.array_equal(a, b), f"BF16 bit mismatch on {k}"
            else:
                a = np.array(ref_p[k], dtype=np.float32).view(np.uint32)
                b = np.array(cmp_p[k], dtype=np.float32).view(np.uint32)
                assert np.array_equal(a, b), f"FP32 bit mismatch on {k}"
        for k in opt_ref.q_state:
            for a_arr, b_arr in zip(opt_ref.q_state[k], opt_cmp.q_state[k], strict=True):
                assert np.array_equal(np.array(a_arr), np.array(b_arr)), f"q_state mismatch on {k}"
        for k in opt_ref.fp32_state:
            for a_arr, b_arr in zip(opt_ref.fp32_state[k], opt_cmp.fp32_state[k], strict=True):
                a_u = np.array(a_arr, dtype=np.float32).view(np.uint32)
                b_u = np.array(b_arr, dtype=np.float32).view(np.uint32)
                assert np.array_equal(a_u, b_u), f"fp32_state mismatch on {k}"


def _parse_mlx_version_tuple(raw: str) -> tuple[int, int, int]:
    parts: list[int] = []
    for seg in raw.split(".")[:3]:
        digits = "".join(ch for ch in seg if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    while len(parts) < 3:
        parts.append(0)
    return (parts[0], parts[1], parts[2])


def test_metal_fp32_island_inplace_donation_and_grad_release() -> None:
    """Verify giant FP32 island fusion, grad release, and in-place donation on MLX >= 0.30.1."""
    import mlx.core as mx
    import mlx.nn as nn

    def _mem(kind: str) -> float:
        fn = getattr(mx, f"get_{kind}_memory", None)
        val = fn() if callable(fn) else getattr(mx.metal, f"get_{kind}_memory")()
        return float(val) / (1024.0**3)

    def _clear() -> None:
        gc.collect()
        fn = getattr(mx, "clear_cache", None) or mx.metal.clear_cache
        fn()

    def _reset_peak() -> None:
        fn = getattr(mx, "reset_peak_memory", None) or mx.metal.reset_peak_memory
        fn()

    _clear()
    # 32768 x 1024 = 33.55M params -> BF16 weight/grad 0.0625 GiB, 3x FP32 states 0.375 GiB.
    model = nn.Module()
    model.embed_tokens = mx.random.normal((32768, 1024)).astype(mx.bfloat16) * 0.02
    mx.eval(model.parameters())
    opt = ZipSRAdamW(learning_rate=1e-4, weight_decay=0.01)

    g1 = {"embed_tokens": mx.random.normal((32768, 1024)).astype(mx.bfloat16) * 0.01}
    mx.eval(g1)
    opt.step_model(model, g1, consume_grads=True)
    assert g1 == {}
    del g1
    _clear()

    g2 = {"embed_tokens": mx.random.normal((32768, 1024)).astype(mx.bfloat16) * 0.01}
    mx.eval(g2)
    active_before = _mem("active")
    _reset_peak()
    opt.step_model(model, g2, consume_grads=True)
    assert g2 == {}
    del g2
    peak_step2 = _mem("peak")
    active_after = _mem("active")

    # T1-3 must free the 0.0625 GiB BF16 gradient buffer immediately.
    assert (active_before - active_after) > 0.05
    spike_gib = peak_step2 - active_before
    mlx_ver = _parse_mlx_version_tuple(getattr(mx, "__version__", "0.0.0"))
    if mlx_ver >= (0, 30, 1):
        # MLX >= 0.30.1 fixes compiled.cpp `!is_constant(i)`: T1-0 + T1-3 donate all 4 outputs.
        assert spike_gib < 0.08, (
            f"Expected in-place FP32+grad donation on MLX {mx.__version__}, got {spike_gib:.4f} GiB"
        )
    else:
        # MLX <= 0.30.0 has upstream compiled.cpp `is_constant(i)` typo (no compiled donation),
        # but shaped giant-island compile fuses g.astype(f32), cutting +0.5625 -> +0.4375 GiB.
        assert spike_gib <= 0.45, (
            f"Expected shaped giant-island fusion (spike <= 0.45 GiB), got {spike_gib:.4f} GiB"
        )
    del model, opt
    _clear()


def test_metal_hoisted_dims_seed_flags_and_step_u_zero_bit_parity() -> None:
    """Verify T1-2 hoisted dims_seed_flags + step_u match CPU oracle 0-bit across steps 1 and 2."""
    import mlx.core as mx

    rng = np.random.default_rng(20261227)
    p0_u16 = (rng.standard_normal(256).astype(np.float32).view(np.uint32) >> np.uint32(16)).astype(
        np.uint16
    )
    g1 = rng.standard_normal(256).astype(np.float32) * np.float32(0.1)
    g2 = rng.standard_normal(256).astype(np.float32) * np.float32(0.1)
    cfg = ZipSRConfig(learning_rate=1e-3, weight_decay=0.01, seed=99)
    dims_sf = build_adamw_dims_seed_flags(256, 99, cfg, mx)

    z_q = np.zeros(128, dtype=np.uint8)
    z_s = np.zeros(2, dtype=np.float32)
    ref1 = step_adamw_cpu_ref(p0_u16, g1, z_q, z_s, z_q, z_s, step=1, cfg=cfg)
    ref2 = step_adamw_cpu_ref(ref1[0], g2, ref1[1], ref1[2], ref1[3], ref1[4], step=2, cfg=cfg)

    sc1 = compute_step_scalars(cfg, step=1)
    out1 = launch_adamw_block128(
        mx.array(p0_u16),
        mx.array(g1),
        (mx.array(z_q), mx.array(z_s), mx.array(z_q), mx.array(z_s)),
        numel=256,
        scalars=sc1,
        seed=99,
        step=1,
        is_first=True,
        cfg=cfg,
        fparams=build_adamw_fparams(sc1, cfg, mx),
        dims_seed_flags=dims_sf,
        step_u=build_adamw_step_u(1, True, mx),
    )
    mx.eval(*out1)

    sc2 = compute_step_scalars(cfg, step=2)
    out2 = launch_adamw_block128(
        out1[0],
        mx.array(g2),
        (out1[1], out1[2], out1[3], out1[4]),
        numel=256,
        scalars=sc2,
        seed=99,
        step=2,
        is_first=False,
        cfg=cfg,
        fparams=build_adamw_fparams(sc2, cfg, mx),
        dims_seed_flags=dims_sf,
        step_u=build_adamw_step_u(2, False, mx),
    )
    mx.eval(*out2)
    dtypes = (np.uint16, np.uint8, np.float32, np.uint8, np.float32)
    for got_mx, ref_np, dt in zip(out2, ref2, dtypes, strict=True):
        assert np.array_equal(np.array(got_mx, dtype=dt), ref_np)
