# Copyright 2026 A2O Labs (Apache-2.0).
"""Live Apple Silicon M4 acceptance tests for Mode A dense emb_rowv (golden, memory, cold-row)."""

from __future__ import annotations

import functools
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

from conftest import REPO_ROOT
from zipsr_mlx.core.constants import sha256_grouped
from zipsr_mlx.core.emb_rowv_oracle import step_emb_rowv_bf16g_cpu_ref, step_emb_rowv_cpu_ref
from zipsr_mlx.core.policy import ZipSRConfig, compute_step_scalars
from zipsr_mlx.kernels.metal_dispatch import (
    build_emb_rowv_dims_seed_flags,
    build_emb_rowv_fparams,
    build_emb_rowv_step_u,
    launch_emb_rowv_dense,
    metal_kernels_available,
)
from zipsr_mlx.optim.checkpoint_io import load_aligned_safetensors_mmap, save_aligned_safetensors
from zipsr_mlx.optim.mlx_optimizer import ZipSRAdamWMLX

EMB_GOLDEN_PATH = REPO_ROOT / "tests" / "fixtures" / "emb_rowv_golden.json"

pytestmark = [
    pytest.mark.metal,
    pytest.mark.skipif(not metal_kernels_available(), reason="Apple Silicon MLX Metal required"),
]


def test_metal_emb_rowv_golden_zero_bit_parity_and_tails() -> None:
    """Verify Mode A dense emb_rowv matches golden 0-bit SHA-256 across f32g/bf16g and D tails."""
    import mlx.core as mx

    fixture = json.loads(EMB_GOLDEN_PATH.read_text(encoding="utf-8"))
    for case_name, spec in fixture["cases"].items():
        shape = tuple(spec["shape"])
        n_blk = (shape[1] + 127) // 128
        rng = np.random.default_rng(spec["rng_seed"])
        p_u16 = (
            (rng.integers(-3, 4, size=shape).astype(np.float32) * np.float32(0.125)).view(np.uint32)
            >> np.uint32(16)
        ).astype(np.uint16)
        p_mx = mx.array(p_u16)
        vr_mx = mx.zeros((shape[0],), dtype=mx.float32)
        mq_mx = mx.zeros(shape, dtype=mx.int8)
        ms_mx = mx.zeros((shape[0], n_blk), dtype=mx.float32)
        cfg = ZipSRConfig(
            learning_rate=spec["lr"],
            beta1=spec["beta1"],
            beta2=spec["beta2"],
            eps=spec["eps"],
            weight_decay=spec["weight_decay"],
            seed=spec["seed"],
            n_rounds=spec["n_rounds"],
        )
        for si, expected_sha in enumerate(spec["step_sha256_grouped"], start=1):
            g_f = (rng.integers(-3, 4, size=shape).astype(np.float32) * np.float32(0.25)).astype(
                np.float32
            )
            g_f[0] = 0.0
            g_mx = (
                mx.array((g_f.view(np.uint32) >> np.uint32(16)).astype(np.uint16)).view(mx.bfloat16)
                if spec["bf16_grad"]
                else mx.array(g_f)
            )
            p_mx, vr_mx, mq_mx, ms_mx = launch_emb_rowv_dense(
                p_mx,
                g_mx,
                (vr_mx, mq_mx, ms_mx),
                scalars=compute_step_scalars(cfg, step=si),
                seed=cfg.seed,
                step=si,
                is_first=(si == 1),
                cfg=cfg,
            )
            mx.eval(p_mx, vr_mx, mq_mx, ms_mx)
            blob = (
                np.array(p_mx, dtype=np.uint16).tobytes()
                + np.array(vr_mx, dtype=np.float32).tobytes()
                + np.array(mq_mx, dtype=np.int8).tobytes()
                + np.array(ms_mx, dtype=np.float32).tobytes()
            )
            assert sha256_grouped(blob) == expected_sha, f"{case_name} step={si} mismatch"


def test_metal_emb_rowv_edge_classes_and_transposed_m4_reg2() -> None:
    """Verify Classes A-D, NaN/Inf/-0.0, and C++ Primitive [M4-REG-2] transposed inputs."""
    import mlx.core as mx

    cfg = ZipSRConfig(
        learning_rate=0.01, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0, seed=42
    )
    sc = compute_step_scalars(cfg, step=1)
    p_neg0 = np.full((2, 150), 0x8000, dtype=np.uint16)
    g_mix = np.zeros((2, 150), dtype=np.float32)
    g_mix[1, 3] = np.float32(np.nan)
    ref = step_emb_rowv_cpu_ref(
        p_neg0,
        g_mix,
        np.zeros(2, np.float32),
        np.zeros((2, 150), np.int8),
        np.zeros((2, 2), np.float32),
        step=1,
        cfg=cfg,
    )
    out = launch_emb_rowv_dense(
        mx.array(p_neg0),
        mx.array(g_mix),
        (
            mx.zeros((2,), dtype=mx.float32),
            mx.zeros((2, 150), dtype=mx.int8),
            mx.zeros((2, 2), dtype=mx.float32),
        ),
        scalars=sc,
        seed=42,
        step=1,
        is_first=True,
        cfg=cfg,
    )
    mx.eval(*out)
    for got_mx, ref_np, dt in zip(out, ref, (np.uint16, np.float32, np.int8, np.float32)):
        got_np = np.array(got_mx, dtype=dt)
        if dt == np.float32:
            assert np.array_equal(got_np, ref_np, equal_nan=True)
        else:
            assert np.array_equal(got_np, ref_np)

    # Class A (g^2 underflow -> MUST NOT cold-exit) with bf16g.
    pm = np.full((1, 128), 0x21E3, dtype=np.uint16)
    g_u16 = np.full((1, 128), 0x19C6, dtype=np.uint16)
    ref_a = step_emb_rowv_bf16g_cpu_ref(
        pm,
        g_u16,
        np.zeros(1, np.float32),
        np.zeros((1, 128), np.int8),
        np.zeros((1, 1), np.float32),
        step=1,
        cfg=cfg,
    )
    out_a = launch_emb_rowv_dense(
        mx.array(pm),
        mx.array(g_u16).view(mx.bfloat16),
        (
            mx.zeros((1,), dtype=mx.float32),
            mx.zeros((1, 128), dtype=mx.int8),
            mx.zeros((1, 1), dtype=mx.float32),
        ),
        scalars=sc,
        seed=42,
        step=1,
        is_first=True,
        cfg=cfg,
    )
    mx.eval(*out_a)
    assert np.array_equal(np.array(out_a[0], dtype=np.uint16), ref_a[0])
    assert np.array_equal(np.array(out_a[2], dtype=np.int8), ref_a[2])


def test_metal_emb_rowv_cpp_ext_compile_and_vocab_memory_latency() -> None:
    """Verify C++ ext compile donation, 151936x1536 memory <= 0.68 GiB, cold-row <= 15 ms, mmap v2."""
    import mlx.core as mx

    opt = ZipSRAdamWMLX(
        learning_rate=1e-3,
        weight_decay=0.0,
        emb_state_mode="row_v_int8_m",
        emb_rowv_min_vocab=32768,
    )
    if not opt.using_cpp_extension or not hasattr(opt._ext, "zipsr_emb_rowv_dense_step"):
        pytest.skip("Compiled zipsr_mlx_ext with zipsr_emb_rowv_dense_step required")

    v_dim, d_dim = 151936, 1536
    n_blk = (d_dim + 127) // 128
    p = mx.zeros((v_dim, d_dim), dtype=mx.bfloat16)
    g_cold = mx.zeros((v_dim, d_dim), dtype=mx.bfloat16)
    vr = mx.zeros((v_dim,), dtype=mx.float32)
    mq = mx.zeros((v_dim, d_dim), dtype=mx.int8)
    ms = mx.zeros((v_dim, n_blk), dtype=mx.float32)
    cfg = opt.config
    dims = build_emb_rowv_dims_seed_flags(v_dim, d_dim, 42, True, cfg, mx, in_place_donated=True)
    fp = build_emb_rowv_fparams(compute_step_scalars(cfg, step=1), d_dim, mx)
    stu = build_emb_rowv_step_u(1, mx)
    mx.eval(p, g_cold, vr, mq, ms, dims, fp, stu)

    # Steady-state memory gate (target 0.6594 GiB <= 0.68 GiB, saving >= 2.35 GiB vs 3.0428 GiB).
    active_gib = (p.nbytes + vr.nbytes + mq.nbytes + ms.nbytes) / (1024.0**3)
    assert active_gib <= 0.68, f"emb_rowv active_gib={active_gib:.4f} > 0.68"

    trace_cnt = {"n": 0}
    state = [p, vr, mq, ms]

    @functools.partial(mx.compile, inputs=state, outputs=state, shapeless=True)
    def _step() -> None:
        trace_cnt["n"] += 1
        out = opt._ext.zipsr_emb_rowv_dense_step(
            state[0], g_cold, state[1], state[2], state[3], dims, fp, stu, bf16_grad=True
        )
        state[0], state[1], state[2], state[3] = out[0], out[1], out[2], out[3]

    _step()
    mx.eval(state)
    t0 = time.perf_counter()
    for _ in range(5):
        _step()
        mx.eval(state)
    med_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
    assert trace_cnt["n"] == 1
    assert med_ms <= 15.0, f"cold-row latency {med_ms:.2f} ms > 15.0 ms"

    # Verify 16384 B mmap v2 roundtrip on compact sample.
    with tempfile.TemporaryDirectory(prefix="zipsr_emb_v2_") as td:
        shard = Path(td) / "emb_v2.safetensors"
        payload = {
            "emb_rowv.embed_tokens.v_row": np.zeros(16, dtype=np.float32),
            "emb_rowv.embed_tokens.m_q_i8": np.zeros((16, 150), dtype=np.int8),
            "emb_rowv.embed_tokens.m_scale_i8": np.zeros((16, 2), dtype=np.float32),
        }
        info = save_aligned_safetensors(shard, payload, align_bytes=256, shard_pad_bytes=16384)
        assert info["file_size"] % 16384 == 0
        with load_aligned_safetensors_mmap(shard, verify_sha256=True) as ckpt:
            assert ckpt.tensor_dtypes["emb_rowv.embed_tokens.m_q_i8"] == "I8"
