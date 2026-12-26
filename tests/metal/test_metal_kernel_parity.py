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
        b"".join(np.array(x, dtype=dt).tobytes() for x, dt in zip(out_a, dtypes))
    )
    assert digest == g["adamw_block128_nf4_dyn4"]["sha256_grouped"]
