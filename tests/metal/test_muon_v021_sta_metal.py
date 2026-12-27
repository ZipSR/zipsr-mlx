# Copyright 2026 A2O Labs (Apache-2.0).
"""Live Apple Silicon Metal tests for STA-F4-1/2/4 (Kernel 4v, Aurora, RMS-matched, fast_edge)."""

from __future__ import annotations

import hashlib
import math
import time

import numpy as np
import pytest

from zipsr_mlx.core.muon_oracle import step_muon_bf16_sr_writeback_cpu_ref
from zipsr_mlx.kernels.metal_dispatch import launch_muon_bf16_sr_writeback, metal_kernels_available
from zipsr_mlx.kernels.metal_sparse_muon import launch_muon_sparse_tile_bf16_sr_writeback
from zipsr_mlx.optim import _muon_sparse_tile as sta
from zipsr_mlx.optim.muon import ZipSRMuon, polar_express_ortho

pytestmark = [
    pytest.mark.metal,
    pytest.mark.skipif(not metal_kernels_available(), reason="Apple Silicon MLX Metal required"),
]


def _sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def test_metal_kernel4v_zero_bit_parity_and_global_gid_invariance() -> None:
    """Verify Kernel 4v matches CPU oracle and dense Kernel 4 0-bit; unselected unchanged."""
    import mlx.core as mx

    rng = np.random.default_rng(20261227)
    shape = (256, 300)
    p_u16 = (rng.standard_normal(shape).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    p_u16[0, :4] = np.array([0x0000, 0x8000, 0x3F80, 0xBF80], dtype=np.uint16)
    o_f32 = rng.standard_normal(shape).astype(np.float32)
    o_f32[0, :4] = np.array([-0.0, 0.0, 0.0, -0.0], dtype=np.float32)
    o_bf_u16 = (o_f32.view(np.uint32) >> 16).astype(np.uint16)

    for mode in ("2d", "1d_short"):
        for use_cwd in (False, True):
            for is_bf16 in (False, True):
                ra = np.zeros((shape[0],), dtype=np.uint32)
                ca = np.zeros(((shape[1] + 127) // 128,), dtype=np.uint32)
                ri, ci, r_lut, c_lut = sta.select_sparse_tile_indices(
                    ra, ca, shape, frac=0.5, mode=mode, step_idx=0
                )
                o_src = o_bf_u16 if is_bf16 else o_f32
                o_sub_np = o_src[np.ix_(ri, ci)]
                o_sub_mx = mx.array(o_sub_np).view(mx.bfloat16) if is_bf16 else mx.array(o_sub_np)
                o_full_mx = mx.array(o_src).view(mx.bfloat16) if is_bf16 else mx.array(o_src)
                got_mx = launch_muon_sparse_tile_bf16_sr_writeback(
                    mx.array(p_u16).reshape((-1,)),
                    o_sub_mx,
                    mx.array(r_lut, dtype=mx.int32),
                    mx.array(c_lut, dtype=mx.int32),
                    full_shape=shape,
                    decay=0.985,
                    eff_lr=0.03,
                    seed=99,
                    step=5,
                    n_rounds=7,
                    use_cwd=use_cwd,
                )
                dense_mx = launch_muon_bf16_sr_writeback(
                    mx.array(p_u16).reshape((-1,)),
                    o_full_mx.reshape((-1,)),
                    decay=0.985,
                    eff_lr=0.03,
                    seed=99,
                    step=5,
                    n_rounds=7,
                    use_cwd=use_cwd,
                )
                mx.eval(got_mx, dense_mx)
                got = np.array(got_mx, dtype=np.uint16).reshape(shape)
                dense = np.array(dense_mx, dtype=np.uint16).reshape(shape)
                ref = sta.step_muon_sparse_tile_bf16_sr_writeback_cpu_ref(
                    p_u16, o_sub_np, r_lut, c_lut, decay=0.985, eff_lr=0.03,
                    seed=99, step=5, n_rounds=7, use_cwd=use_cwd, o_is_bf16_u16=is_bf16,
                )  # fmt: skip
                ref_dense = step_muon_bf16_sr_writeback_cpu_ref(
                    p_u16, o_src, decay=0.985, eff_lr=0.03,
                    seed=99, step=5, n_rounds=7, use_cwd=use_cwd, o_is_bf16_u16=is_bf16,
                )  # fmt: skip
                mask = (r_lut[:, None] >= 0) & (c_lut[None, :] >= 0)
                assert _sha256(got) == _sha256(ref)
                assert _sha256(dense) == _sha256(ref_dense)
                assert np.array_equal(got[mask], dense[mask])
                assert np.array_equal(got[~mask], p_u16[~mask])


def test_metal_sta_aurora_and_rms_matched_wd_decoupling() -> None:
    """Verify STA-F4-1 zero-row safety and STA-F4-2 1.50x cap + decoupled WD on Metal."""
    import mlx.core as mx

    rng = np.random.default_rng(17)
    for shape in ((64, 32), (32, 64)):
        raw = rng.standard_normal(shape).astype(np.float32)
        raw[0, :] = 0.0
        u = mx.array(raw, dtype=mx.bfloat16)
        o_aur = polar_express_ortho(u, work_dtype="bfloat16", ortho_precond="aurora_diag")
        mx.eval(o_aur)
        out_np = np.array(o_aur.astype(mx.float32))
        assert np.isfinite(out_np).all()
        assert np.all(out_np[0, :] == 0.0)

    p = mx.ones((256, 256), dtype=mx.float32)
    g_zero = mx.zeros((256, 256), dtype=mx.float32)
    opt = ZipSRMuon(
        learning_rate=0.02,
        weight_decay=0.01,
        adjust_lr_mode="rms_matched",
        ortho_precond="aurora_diag",
    )
    p_after = opt._step_muon_param("model.layers.0.mlp.gate_proj.weight", p, g_zero, 1, 0.02, mx)
    expected = 1.0 - 0.02 * 0.01
    assert np.allclose(np.array(p_after), expected, rtol=1e-6, atol=1e-6)
    eff_cap, dec_cap = sta.resolve_muon_eff_lr_and_decay(
        0.02, (4096, 14336), mx.full((16, 16), 1e-4, dtype=mx.float32), "rms_matched", 0.01, mx
    )
    moon_gain = 0.2 * math.sqrt(14336.0)
    assert math.isclose(eff_cap, 0.02 * 1.50 * moon_gain, rel_tol=1e-5)
    assert math.isclose(dec_cap, expected, rel_tol=1e-12)


def test_metal_sta_aurora_high_rank_512x256_opnorm() -> None:
    """Verify high-rank 512x256 BF16 aurora_diag preserves orthogonality without sqrt(N) collapse."""
    import mlx.core as mx

    rng = np.random.default_rng(20261227)
    raw = rng.standard_normal((512, 256)).astype(np.float32)
    raw[10:20, :] *= np.float32(100.0)
    raw[20:40, :] = raw[20:21, :] + np.float32(1e-3) * rng.standard_normal((20, 256)).astype(
        np.float32
    )
    zero_rows = [0, 1, 255, 511]
    raw[zero_rows, :] = 0.0
    u = mx.array(raw, dtype=mx.bfloat16)
    eye = np.eye(256, dtype=np.float32)
    for variant in ("nanochat_prebaked_1p02", "smooth_knee_8bit_1p02"):
        o_aur = polar_express_ortho(
            u, variant=variant, work_dtype="bfloat16", ortho_precond="aurora_diag"
        )
        mx.eval(o_aur)
        out = np.array(o_aur.astype(mx.float32))
        assert np.isfinite(out).all()
        assert np.all(out[zero_rows, :] == 0.0)
        rel_err = float(np.linalg.norm(out.T @ out - eye, "fro") / math.sqrt(256.0))
        assert rel_err <= 0.25, f"{variant} M4 high-rank err={rel_err:.4f} > 0.25"


def test_metal_fast_edge_ffn_4096x14336_speedup_and_attn_dense() -> None:
    """Measure real M4 speedup on 4096x14336 FFN and confirm Attention stays 100% dense."""
    import mlx.core as mx

    shape = (4096, 14336)
    p_ffn = mx.random.normal(shape).astype(mx.bfloat16)
    g_ffn = mx.random.normal(shape).astype(mx.bfloat16)
    p_attn = mx.random.normal((256, 256)).astype(mx.bfloat16)
    g_attn = mx.random.normal((256, 256)).astype(mx.bfloat16)
    mx.eval(p_ffn, g_ffn, p_attn, g_attn)

    def _bench(frac: float, mode: str) -> tuple[float, int]:
        opt = ZipSRMuon(
            learning_rate=0.02,
            weight_decay=0.01,
            adjust_lr_mode="rms_matched",
            sparse_tile_frac=frac,
            sparse_tile_mode=mode,
            sparse_tile_ffn_only=True,
        )
        name_ffn = "model.layers.0.mlp.gate_proj.weight"
        name_attn = "model.layers.0.self_attn.q_proj.weight"
        opt._step_muon_param(name_attn, p_attn, g_attn, 1, 0.02, mx)
        assert name_attn not in opt._sparse_ages
        p_cur = opt._step_muon_param(name_ffn, p_ffn, g_ffn, 1, 0.02, mx)
        times = []
        for s in range(2, 5):
            t0 = time.perf_counter()
            p_cur = opt._step_muon_param(name_ffn, p_cur, g_ffn, s, 0.02, mx)
            times.append((time.perf_counter() - t0) * 1000.0)
        return float(np.median(times)), int(opt.memory_summary()["sparse_age_bytes"])

    dense_ms, dense_age = _bench(1.0, "2d")
    s2d_ms, s2d_age = _bench(0.5, "2d")
    s1d_ms, s1d_age = _bench(0.5, "1d_short")
    assert dense_age == 0
    assert s2d_age == 16832 and s1d_age == 16832
    assert s2d_ms < dense_ms, f"2d fast_edge {s2d_ms:.2f}ms not faster than dense {dense_ms:.2f}ms"
    assert s1d_ms < dense_ms, (
        f"1d_short fast_edge {s1d_ms:.2f}ms not faster than dense {dense_ms:.2f}ms"
    )
