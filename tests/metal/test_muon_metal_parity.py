# Copyright 2026 A2O Labs (Apache-2.0).
"""Live Apple Silicon Metal 3.1 parity tests for ZipSR-Muon v0.1.3 (Kernel 4 & ZipSRMuon)."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from conftest import REPO_ROOT
from zipsr_mlx.core.constants import sha256_grouped
from zipsr_mlx.kernels.metal_dispatch import (
    launch_muon_bf16_sr_writeback,
    launch_muon_int8,
    metal_kernels_available,
)
from zipsr_mlx.optim.muon import ZipSRMuon, polar_express_ortho

pytestmark = [
    pytest.mark.metal,
    pytest.mark.skipif(not metal_kernels_available(), reason="Apple Silicon MLX Metal required"),
]

MUON_INT8_GOLDEN_PATH = REPO_ROOT / "tests" / "fixtures" / "muon_int8_e8m0_golden.json"
MUON_WB_GOLDEN_PATH = REPO_ROOT / "tests" / "fixtures" / "muon_bf16_sr_cwd_golden.json"


def _sha16(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:16]


def test_metal_muon_int8_5x_golden_and_bf16_grad_parity() -> None:
    """Verify 5/5 INT8-RTN+UE8M0 blocks and native BF16 grad 0-bit parity on Metal."""
    import mlx.core as mx

    raw = MUON_INT8_GOLDEN_PATH.read_bytes()
    assert hashlib.sha256(raw).hexdigest()[:16] == "804fcdf7ef44f1e6"
    blocks = json.loads(raw.decode("utf-8"))["blocks"]
    for name, blk in blocks.items():
        g_np = (
            np.array([int(h, 16) for h in blk["input_u32_hex"]], dtype=np.uint32)
            .view(np.float32)
            .reshape(1, 128)
        )
        mq, ms, _upd = launch_muon_int8(
            mx.array(g_np),
            mx.zeros((1, 128), dtype=mx.int8),
            mx.full((1, 1), 127, dtype=mx.uint8),
            beta=0.0,
            is_first=True,
            nesterov=False,
        )
        mx.eval(mq, ms)
        assert int(np.array(ms, dtype=np.uint8)[0, 0]) == blk["e8m0_u8"], name
        assert _sha16(np.array(mq, dtype=np.int8).reshape(-1)) == blk["sha256_16"]["q_int8_rint"]

    rng = np.random.default_rng(20261227)
    g_bf_u16 = (
        rng.standard_normal((5, 200)).astype(np.float32).view(np.uint32) >> np.uint32(16)
    ).astype(np.uint16)
    g_bf_f32 = (g_bf_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    mq_in = mx.zeros((5, 200), dtype=mx.int8)
    ms_in = mx.full((5, 2), 127, dtype=mx.uint8)
    o_f = launch_muon_int8(mx.array(g_bf_f32), mq_in, ms_in, beta=0.95, is_first=True)
    o_b = launch_muon_int8(
        mx.array(g_bf_u16).view(mx.bfloat16), mq_in, ms_in, beta=0.95, is_first=True
    )
    mx.eval(*o_f, *o_b)
    for af, ab in zip(o_f, o_b, strict=True):
        assert sha256_grouped(np.array(af).tobytes()) == sha256_grouped(np.array(ab).tobytes())


def test_metal_kernel4_20x_bf16_sr_cwd_golden() -> None:
    """Verify 20/20 Philox-4x32-7 BF16-SR CWD vectors (SG-1 zero/neg-zero) 0-bit on Metal."""
    import mlx.core as mx

    vectors = json.loads(MUON_WB_GOLDEN_PATH.read_text(encoding="utf-8"))["vectors"]
    assert len(vectors) == 20
    for vec in vectors:
        shape = tuple(vec["shape"])
        p_u16 = np.array([int(h, 16) for h in vec["p_bf16_u16_hex"]], dtype=np.uint16).reshape(
            shape
        )
        if vec["o_is_bf16_u16"]:
            o_u16 = np.array([int(h, 16) for h in vec["o_hex"]], dtype=np.uint16).reshape(shape)
            o_mx = mx.array(o_u16).view(mx.bfloat16)
        else:
            o_f32 = (
                np.array([int(h, 16) for h in vec["o_hex"]], dtype=np.uint32)
                .view(np.float32)
                .reshape(shape)
            )
            o_mx = mx.array(o_f32)
        p_out = launch_muon_bf16_sr_writeback(
            mx.array(p_u16).reshape((-1,)),
            o_mx.reshape((-1,)),
            decay=vec["decay"],
            eff_lr=vec["eff_lr"],
            seed=int(vec["seed_hex"], 16),
            step=vec["step"],
            n_rounds=vec["n_rounds"],
            use_cwd=vec["use_cwd"],
        )
        mx.eval(p_out)
        got = hashlib.sha256(np.array(p_out, dtype=np.uint16).tobytes()).hexdigest()
        assert got == vec["expected_sha256"], f"{vec['id']}: Metal SHA-256 mismatch"


def test_metal_zipsr_muon_end_to_end_variants_and_accounting() -> None:
    """Smoke ZipSRMuon with Polar Express variants, NorMuon, CWD, and hsdp_blake2b."""
    import mlx.core as mx
    import mlx.nn as nn

    class _TinyBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(64, 128)
            self.q_proj = nn.Linear(128, 128, bias=False)
            self.gate_proj = nn.Linear(128, 256, bias=False)
            self.norm = nn.RMSNorm(128)
            self.lm_head = nn.Linear(128, 64, bias=False)

        def __call__(self, x: mx.array) -> mx.array:
            h = self.norm(self.q_proj(self.emb(x)))
            return self.lm_head(h)

    model = _TinyBlock()
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    opt = ZipSRMuon(
        learning_rate=0.02,
        polar_express_variant="nanochat_prebaked_1p02",
        use_normuon=True,
        cwd_2d_only=True,
        seed_mode="hsdp_blake2b",
    )
    x = mx.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=mx.int32)
    y = mx.array([[2, 3, 4, 5], [6, 7, 8, 9]], dtype=mx.int32)
    loss_fn = nn.value_and_grad(
        model, lambda m, inp, tgt: mx.mean(nn.losses.cross_entropy(m(inp), tgt))
    )
    losses = []
    for _ in range(3):
        loss, grads = loss_fn(model, x, y)
        opt.step_model(model, grads)
        losses.append(float(loss.item()))
    assert all(np.isfinite(losses))
    msum = opt.memory_summary()
    assert sorted(opt.muon_state.keys()) == ["gate_proj.weight", "q_proj.weight"]
    assert msum["muon_2d_tensors"] == 2  # q_proj + dense gate_proj; emb/norm/lm_head excluded
    assert abs(msum["muon_2d_bytes_per_param"] - (3.0 + 1.0 / 128.0 + 4.0 / 128.0)) < 1e-12

    u = mx.random.normal((64, 128)).astype(mx.bfloat16)
    o1 = polar_express_ortho(u, variant="nanochat_prebaked_1p02")
    o2 = polar_express_ortho(u, variant="paper_v5_1p01_unbuffered_last")
    mx.eval(o1, o2)
    assert not np.array_equal(np.array(o1.astype(mx.float32)), np.array(o2.astype(mx.float32)))
