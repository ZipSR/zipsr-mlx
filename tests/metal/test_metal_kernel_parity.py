# Copyright 2026 A2O Labs (Apache-2.0).
"""Live Apple Silicon Metal 3.1 0-bit SHA-256 parity tests against CPU oracle."""

from __future__ import annotations

import json

import numpy as np
import pytest

from conftest import GOLDEN_PATH
from zipsr_mlx.core.constants import sha256_grouped
from zipsr_mlx.core.policy import ZipSRConfig, compute_step_scalars
from zipsr_mlx.kernels.metal_dispatch import (
    get_bf16_sr_kernel,
    get_philox_kernel,
    launch_adamw_block128,
    launch_muon_int8,
    metal_kernels_available,
)

pytestmark = [
    pytest.mark.metal,
    pytest.mark.skipif(not metal_kernels_available(), reason="Apple Silicon MLX Metal required"),
]


def _load_golden() -> dict:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def test_metal_philox_and_bf16_sr_exact_sha256() -> None:
    """Verify Philox-4x32-7 and BF16-SR Metal kernels match golden SHA-256 0-bit."""
    import mlx.core as mx

    g = _load_golden()
    gp = g["philox4x32_7"]
    offs = np.array(gp["offsets"], dtype=np.uint64)
    seed = int(gp["seed"], 16)
    out = get_philox_kernel()(
        inputs=[
            mx.array((offs & 0xFFFFFFFF).astype(np.uint32)),
            mx.array(((offs >> 32) & 0xFFFFFFFF).astype(np.uint32)),
            mx.array([len(offs)], dtype=mx.uint32),
            mx.array(
                [
                    seed & 0xFFFFFFFF,
                    (seed >> 32) & 0xFFFFFFFF,
                    gp["step_counter"],
                    0,
                    gp["n_rounds"],
                ],
                dtype=mx.uint32,
            ),
        ],
        output_shapes=[(len(offs),)] * 4,
        output_dtypes=[mx.uint32] * 4,
        grid=(len(offs), 1, 1),
        threadgroup=(min(32, len(offs)), 1, 1),
    )
    mx.eval(*out)
    assert (
        sha256_grouped(b"".join(np.array(x, dtype=np.uint32).tobytes() for x in out))
        == gp["sha256_grouped"]
    )

    gb = g["bf16_sr_special"]
    in_f32 = np.array([int(h, 16) for h in gb["in_f32_hex"]], dtype=np.uint32).view(np.float32)
    r16 = np.array(gb["r16"], dtype=np.uint32)
    (out_sr,) = get_bf16_sr_kernel()(
        inputs=[mx.array(in_f32), mx.array(r16), mx.array([len(r16)], dtype=mx.uint32)],
        output_shapes=[(len(r16),)],
        output_dtypes=[mx.uint16],
        grid=(len(r16), 1, 1),
        threadgroup=(min(32, len(r16)), 1, 1),
    )
    mx.eval(out_sr)
    assert sha256_grouped(np.array(out_sr, dtype=np.uint16).tobytes()) == gb["sha256_grouped"]


def test_metal_muon_and_adamw_exact_sha256() -> None:
    """Verify FTZ-fixed Muon UE8M0 and host-scalar AdamW Metal kernels match 0-bit."""
    import mlx.core as mx

    g = _load_golden()
    edge_rows = np.zeros((5, 128), dtype=np.float32)
    edge_rows[1, :4] = np.array([1.0, 0.5, 1.5, 2.5], dtype=np.float32)
    edge_rows[2, 0] = 1e-38
    edge_rows[3, :4] = np.array([-3.0, -2.5, -1.5, -0.5], dtype=np.float32)
    edge_rows[4, :4] = np.array([1000.0, -1000.0, 500.0, -500.0], dtype=np.float32)
    mq, ms, upd = launch_muon_int8(
        mx.array(edge_rows),
        mx.zeros((5, 128), dtype=mx.int8),
        mx.full((5, 1), 127, dtype=mx.uint8),
        beta=0.0,
        is_first=True,
        nesterov=False,
    )
    mx.eval(mq, ms, upd)
    gm = g["muon_int8_ue8m0_edges"]
    assert (
        sha256_grouped(
            np.array(mq, dtype=np.int8).tobytes()
            + np.array(ms, dtype=np.uint8).tobytes()
            + np.array(upd, dtype=np.uint16).tobytes()
        )
        == gm["sha256_grouped"]
    )

    rng = np.random.default_rng(20261226)
    p0 = (rng.standard_normal(256).astype(np.float32) * np.float32(0.05)).view(np.uint32)
    g0 = rng.standard_normal(256).astype(np.float32) * np.float32(0.1)
    cfg = ZipSRConfig(learning_rate=1e-3, weight_decay=0.0, seed=20261226)
    out_a = launch_adamw_block128(
        mx.array((p0 >> np.uint32(16)).astype(np.uint16)),
        mx.array(g0),
        (
            mx.zeros((128,), dtype=mx.uint8),
            mx.ones((2,), dtype=mx.float32),
            mx.zeros((128,), dtype=mx.uint8),
            mx.ones((2,), dtype=mx.float32),
        ),
        numel=256,
        scalars=compute_step_scalars(cfg, step=1),
        seed=20261226,
        step=1,
        is_first=True,
        cfg=cfg,
    )
    mx.eval(*out_a)
    dtypes = (np.uint16, np.uint8, np.float32, np.uint8, np.float32)
    digest = sha256_grouped(
        b"".join(np.array(x, dtype=dt).tobytes() for x, dt in zip(out_a, dtypes, strict=True))
    )
    assert digest == g["adamw_block128_nf4_dyn4"]["sha256_grouped"]


def test_metal_muon_multistep_3x200_and_ftz_nan_edges() -> None:
    """Verify 2-step Muon (3, 200) SHA-256 plus FTZ 1e-36/1e-37 and NaN/Inf=255."""
    import mlx.core as mx

    g = _load_golden()
    rng = np.random.default_rng(777)
    g1 = rng.standard_normal((3, 200)).astype(np.float32)
    g2 = rng.standard_normal((3, 200)).astype(np.float32)
    mq1, ms1, u1 = launch_muon_int8(
        mx.array(g1),
        mx.zeros((3, 200), dtype=mx.int8),
        mx.full((3, 2), 127, dtype=mx.uint8),
        beta=0.95,
        is_first=True,
        nesterov=True,
    )
    mx.eval(mq1, ms1, u1)
    assert (
        sha256_grouped(
            np.array(mq1, dtype=np.int8).tobytes()
            + np.array(ms1, dtype=np.uint8).tobytes()
            + np.array(u1, dtype=np.uint16).tobytes()
        )
        == g["muon_step1_3x200"]["sha256_grouped"]
    )
    mq2, ms2, u2 = launch_muon_int8(
        mx.array(g2), mq1, ms1, beta=0.95, is_first=False, nesterov=True
    )
    mx.eval(mq2, ms2, u2)
    assert (
        sha256_grouped(
            np.array(mq2, dtype=np.int8).tobytes()
            + np.array(ms2, dtype=np.uint8).tobytes()
            + np.array(u2, dtype=np.uint16).tobytes()
        )
        == g["muon_step2_3x200"]["sha256_grouped"]
    )

    mat = np.zeros((4, 128), dtype=np.float32)
    mat[0, 0] = np.float32(1e-36)
    mat[1, 0] = np.float32(1e-37)
    mat[2, 0] = np.float32(np.nan)
    mat[3, 0] = np.float32(np.inf)
    mqe, mse, _ = launch_muon_int8(
        mx.array(mat),
        mx.zeros((4, 128), dtype=mx.int8),
        mx.full((4, 1), 127, dtype=mx.uint8),
        beta=0.95,
        is_first=True,
        nesterov=True,
    )
    mx.eval(mqe, mse)
    ms_np = np.array(mse, dtype=np.uint8)
    mq_np = np.array(mqe, dtype=np.int8)
    assert int(ms_np[0, 0]) == 0
    assert int(ms_np[1, 0]) == 0
    assert int(ms_np[2, 0]) == 255
    assert int(ms_np[3, 0]) == 255
    assert int(mq_np[2, 0]) == 0
    assert int(mq_np[3, 0]) == 0


def test_metal_bf16_sr_low_payload_nan_and_sub_ulp_wd() -> None:
    """Verify low-payload NaN quietizes and factored lr_wd avoids 2^-25 dead zone."""
    import mlx.core as mx

    nan_in = np.array([0x7F800001, 0xFF800001], dtype=np.uint32).view(np.float32)
    (out_sr,) = get_bf16_sr_kernel()(
        inputs=[
            mx.array(nan_in),
            mx.array(np.array([65535, 65535], dtype=np.uint32)),
            mx.array([2], dtype=mx.uint32),
        ],
        output_shapes=[(2,)],
        output_dtypes=[mx.uint16],
        grid=(2, 1, 1),
        threadgroup=(2, 1, 1),
    )
    mx.eval(out_sr)
    out_np = np.array(out_sr, dtype=np.uint16)
    assert int(out_np[0]) == 0x7FC0
    assert int(out_np[1]) == 0xFFC0

    # Zero gradient, lr=2e-6, wd=0.01 -> lr_wd_host = 2e-8 (> 0), should match CPU oracle 0-bit.
    from zipsr_mlx.core.oracle import step_adamw_cpu_ref

    p0_u16 = np.full(128, 0x3F80, dtype=np.uint16)  # 1.0 in BF16
    g0 = np.zeros(128, dtype=np.float32)
    cfg = ZipSRConfig(learning_rate=2e-6, weight_decay=0.01, seed=1234)
    ref = step_adamw_cpu_ref(
        p0_u16,
        g0,
        np.zeros(64, dtype=np.uint8),
        np.ones(1, dtype=np.float32),
        np.zeros(64, dtype=np.uint8),
        np.ones(1, dtype=np.float32),
        step=1,
        cfg=cfg,
    )
    out_m = launch_adamw_block128(
        mx.array(p0_u16),
        mx.array(g0),
        (
            mx.zeros((64,), dtype=mx.uint8),
            mx.ones((1,), dtype=mx.float32),
            mx.zeros((64,), dtype=mx.uint8),
            mx.ones((1,), dtype=mx.float32),
        ),
        numel=128,
        scalars=compute_step_scalars(cfg, step=1),
        seed=1234,
        step=1,
        is_first=True,
        cfg=cfg,
    )
    mx.eval(*out_m)
    assert np.array_equal(np.array(out_m[0], dtype=np.uint16), ref[0])


def test_metal_adamw_nan_neg0_and_cold_block_parity() -> None:
    """Verify 64t Metal Kernel 3 matches CPU oracle 0-bit on NaN, -0.0f, and cold blocks."""
    import mlx.core as mx

    from zipsr_mlx.core.oracle import step_adamw_cpu_ref

    z_q = np.zeros(64, dtype=np.uint8)
    z_s = np.zeros(1, dtype=np.float32)
    p_one = np.full(128, 0x3F80, dtype=np.uint16)
    p_neg0 = np.full(128, 0x8000, dtype=np.uint16)
    g_zero = np.zeros(128, dtype=np.float32)
    g_neg0 = np.full(128, np.float32(-0.0), dtype=np.float32)
    g_nan1 = np.zeros(128, dtype=np.float32)
    g_nan1[17] = np.float32(np.nan)
    g_nana = np.full(128, np.float32(np.nan), dtype=np.float32)
    cfg0 = ZipSRConfig(learning_rate=1e-3, weight_decay=0.0, seed=7)
    cfg0_nc = ZipSRConfig(learning_rate=1e-3, weight_decay=0.0, use_cautious=False, seed=7)
    cfg_wd = ZipSRConfig(learning_rate=1e-2, weight_decay=0.1, seed=7)
    cases = [
        (p_one, g_nan1, cfg0),
        (p_one, g_nan1, cfg0_nc),
        (p_one, g_nana, cfg0),
        (p_one, g_neg0, cfg0),
        (p_neg0, g_zero, cfg0),
        (p_one, g_zero, cfg_wd),
    ]
    dtypes = (np.uint16, np.uint8, np.float32, np.uint8, np.float32)
    for p_arr, g_arr, cfg in cases:
        ref = step_adamw_cpu_ref(p_arr, g_arr, z_q, z_s, z_q, z_s, step=1, cfg=cfg)
        out_m = launch_adamw_block128(
            mx.array(p_arr),
            mx.array(g_arr),
            (mx.array(z_q), mx.array(z_s), mx.array(z_q), mx.array(z_s)),
            numel=128,
            scalars=compute_step_scalars(cfg, step=1),
            seed=cfg.seed,
            step=1,
            is_first=True,
            cfg=cfg,
        )
        mx.eval(*out_m)
        for got_mx, ref_np, dt in zip(out_m, ref, dtypes, strict=True):
            got_np = np.array(got_mx, dtype=dt)
            if dt == np.float32:
                assert np.array_equal(got_np, ref_np, equal_nan=True)
            else:
                assert np.array_equal(got_np, ref_np)
