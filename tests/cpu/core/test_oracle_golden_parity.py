# Copyright 2026 A2O Labs (Apache-2.0).
"""CPU oracle parity tests against frozen SHA-256 golden vectors."""

from __future__ import annotations

import json

import numpy as np
import pytest

from conftest import GOLDEN_PATH
from zipsr_mlx.core.constants import fp32_to_bf16_sr_u16_np, philox4x32_np, sha256_grouped
from zipsr_mlx.core.oracle import step_adamw_cpu_ref, step_muon_int8_cpu_ref
from zipsr_mlx.core.policy import ZipSRConfig


def _load_golden() -> dict:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def test_philox_and_bf16_sr_golden_parity() -> None:
    """Verify Philox-4x32-7 and BF16-SR special values match golden SHA-256."""
    g = _load_golden()
    gp = g["philox4x32_7"]
    offs = np.array(gp["offsets"], dtype=np.int64)
    c0, c1, c2, c3 = philox4x32_np(
        int(gp["seed"], 16), offs, step_counter=gp["step_counter"], n_rounds=gp["n_rounds"]
    )
    assert sha256_grouped(b"".join(x.tobytes() for x in (c0, c1, c2, c3))) == gp["sha256_grouped"]

    gb = g["bf16_sr_special"]
    in_f32 = np.array([int(h, 16) for h in gb["in_f32_hex"]], dtype=np.uint32).view(np.float32)
    r16 = np.array(gb["r16"], dtype=np.uint32)
    out_u16 = fp32_to_bf16_sr_u16_np(in_f32, r16)
    assert sha256_grouped(out_u16.tobytes()) == gb["sha256_grouped"]


def test_muon_edge_cases_and_adamw_step_golden_parity() -> None:
    """Verify Muon INT8-UE8M0 edge cases and block-128 AdamW step match golden SHA-256."""
    g = _load_golden()
    edge_rows = np.zeros((5, 128), dtype=np.float32)
    edge_rows[1, :4] = np.array([1.0, 0.5, 1.5, 2.5], dtype=np.float32)
    edge_rows[2, 0] = 1e-38
    edge_rows[3, :4] = np.array([-3.0, -2.5, -1.5, -0.5], dtype=np.float32)
    edge_rows[4, :4] = np.array([1000.0, -1000.0, 500.0, -500.0], dtype=np.float32)
    mq, ms, upd = step_muon_int8_cpu_ref(
        edge_rows,
        np.zeros((5, 128), dtype=np.int8),
        np.full((5, 1), 127, dtype=np.uint8),
        beta=0.0,
        is_first=True,
        nesterov=False,
    )
    gm = g["muon_int8_ue8m0_edges"]
    assert [int(x) for x in ms[:, 0]] == gm["ue8m0_bytes"]
    assert sha256_grouped(mq.tobytes() + ms.tobytes() + upd.tobytes()) == gm["sha256_grouped"]

    rng = np.random.default_rng(20261226)
    p0 = (rng.standard_normal(256).astype(np.float32) * np.float32(0.05)).view(np.uint32)
    g0 = rng.standard_normal(256).astype(np.float32) * np.float32(0.1)
    p1, qm, sm, qv, sv = step_adamw_cpu_ref(
        (p0 >> np.uint32(16)).astype(np.uint16),
        g0,
        np.zeros(128, dtype=np.uint8),
        np.ones(2, dtype=np.float32),
        np.zeros(128, dtype=np.uint8),
        np.ones(2, dtype=np.float32),
        cfg=ZipSRConfig(learning_rate=1e-3, weight_decay=0.0, seed=20261226),
    )
    ga = g["adamw_block128_nf4_dyn4"]
    assert (
        sha256_grouped(b"".join(x.tobytes() for x in (p1, qm, sm, qv, sv))) == ga["sha256_grouped"]
    )


def test_muon_multistep_3x200_golden_parity() -> None:
    """Verify 2-step Nesterov Muon INT8-UE8M0 on non-multiple-of-128 shape (3, 200)."""
    g = _load_golden()
    rng = np.random.default_rng(777)
    g1 = rng.standard_normal((3, 200)).astype(np.float32)
    g2 = rng.standard_normal((3, 200)).astype(np.float32)
    mq1, ms1, u1 = step_muon_int8_cpu_ref(
        g1,
        np.zeros((3, 200), dtype=np.int8),
        np.full((3, 2), 127, dtype=np.uint8),
        beta=0.95,
        is_first=True,
        nesterov=True,
    )
    assert (
        sha256_grouped(mq1.tobytes() + ms1.tobytes() + u1.tobytes())
        == (g["muon_step1_3x200"]["sha256_grouped"])
    )
    mq2, ms2, u2 = step_muon_int8_cpu_ref(g2, mq1, ms1, beta=0.95, is_first=False, nesterov=True)
    assert (
        sha256_grouped(mq2.tobytes() + ms2.tobytes() + u2.tobytes())
        == (g["muon_step2_3x200"]["sha256_grouped"])
    )


def test_bf16_sr_low_payload_nan_quietizes_and_muon_ftz_edges() -> None:
    """Verify signaling/low-payload NaN quietizes and Muon FTZ/nonfinite sentinels hold."""
    nan_in = np.array([0x7F800001, 0xFF800001], dtype=np.uint32).view(np.float32)
    out = fp32_to_bf16_sr_u16_np(nan_in, np.array([65535, 65535], dtype=np.uint32))
    assert int(out[0]) == 0x7FC0
    assert int(out[1]) == 0xFFC0

    mat = np.zeros((4, 128), dtype=np.float32)
    mat[0, 0] = np.float32(1e-36)
    mat[1, 0] = np.float32(1e-37)
    mat[2, 0] = np.float32(np.nan)
    mat[3, 0] = np.float32(np.inf)
    mq, ms, _ = step_muon_int8_cpu_ref(
        mat,
        np.zeros((4, 128), dtype=np.int8),
        np.full((4, 1), 127, dtype=np.uint8),
        beta=0.95,
        is_first=True,
        nesterov=True,
    )
    assert int(ms[0, 0]) == 0
    assert int(ms[1, 0]) == 0
    assert int(ms[2, 0]) == 255
    assert int(ms[3, 0]) == 255
    assert int(mq[2, 0]) == 0
    assert int(mq[3, 0]) == 0


def test_oracle_shape_guards_reject_invalid_inputs() -> None:
    """Verify CPU oracles reject non-128-aligned AdamW and non-2D Muon inputs."""
    with pytest.raises(ValueError, match="numel % 128 == 0"):
        step_adamw_cpu_ref(
            np.zeros(100, dtype=np.uint16),
            np.zeros(100, dtype=np.float32),
            np.zeros(50, dtype=np.uint8),
            np.ones(1, dtype=np.float32),
            np.zeros(50, dtype=np.uint8),
            np.ones(1, dtype=np.float32),
        )
    with pytest.raises(ValueError, match="2D non-empty"):
        step_muon_int8_cpu_ref(
            np.zeros((128,), dtype=np.float32),
            np.zeros((128,), dtype=np.int8),
            np.full((1,), 127, dtype=np.uint8),
        )
