# Copyright 2026 A2O Labs (Apache-2.0).
"""CPU unit tests for STA-F4-1 Aurora, STA-F4-2 Moonlight WD fix, and STA-F4-4 fast_edge."""

from __future__ import annotations

import math
import re
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from conftest import METAL_PATH, REPO_ROOT
from zipsr_mlx.core.muon_oracle import step_muon_bf16_sr_writeback_cpu_ref
from zipsr_mlx.optim import _muon_sparse_tile as sta
from zipsr_mlx.optim.muon import ZipSRMuon, ZipSRMuonConfig, polar_express_ortho


class _NpArr:
    """Minimal NumPy-backed stand-in for mx.array on CPU-only test runners."""

    def __init__(self, data: np.ndarray, dtype: str = "float32") -> None:
        dt = np.bool_ if dtype == "bool" else np.float32
        self._data = np.asarray(data, dtype=dt)
        self.dtype = dtype
        self.shape = tuple(self._data.shape)
        self.size = int(self._data.size)

    @property
    def T(self) -> _NpArr:
        return _NpArr(self._data.T.copy(), self.dtype)

    def astype(self, dtype: str) -> _NpArr:
        return _NpArr(self._data.copy(), dtype)

    def item(self) -> float:
        return float(self._data.item())

    def __mul__(self, other: Any) -> _NpArr:
        rhs = other._data if isinstance(other, _NpArr) else other
        return _NpArr(self._data * rhs, "float32")

    def __rmul__(self, other: Any) -> _NpArr:
        return self.__mul__(other)

    def __add__(self, other: Any) -> _NpArr:
        rhs = other._data if isinstance(other, _NpArr) else other
        return _NpArr(self._data + rhs, "float32")

    def __truediv__(self, other: Any) -> _NpArr:
        rhs = other._data if isinstance(other, _NpArr) else other
        return _NpArr(self._data / rhs, "float32")

    def __rtruediv__(self, other: Any) -> _NpArr:
        rhs = other._data if isinstance(other, _NpArr) else other
        return _NpArr(rhs / self._data, "float32")

    def __gt__(self, other: Any) -> _NpArr:
        rhs = other._data if isinstance(other, _NpArr) else other
        return _NpArr(self._data > rhs, "bool")

    def __and__(self, other: Any) -> _NpArr:
        rhs = other._data if isinstance(other, _NpArr) else other
        return _NpArr(self._data & rhs, "bool")


def _install_np_mlx(monkeypatch: pytest.MonkeyPatch) -> Any:
    fake_mx = types.ModuleType("mlx.core")
    fake_mx.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
    fake_mx.float32 = "float32"  # type: ignore[attr-defined]
    fake_mx.float16 = "float16"  # type: ignore[attr-defined]
    fake_mx.matmul = lambda a, b: _NpArr(a._data @ b._data, "float32")  # type: ignore[attr-defined]
    fake_mx.sum = lambda a, axis=None, keepdims=False: _NpArr(  # type: ignore[attr-defined]
        np.sum(a._data, axis=axis, keepdims=keepdims), "float32"
    )
    fake_mx.mean = lambda a, axis=None, keepdims=False: _NpArr(  # type: ignore[attr-defined]
        np.mean(a._data, axis=axis, keepdims=keepdims), "float32"
    )
    fake_mx.sqrt = lambda a: _NpArr(np.sqrt(a._data), "float32")  # type: ignore[attr-defined]
    fake_mx.maximum = lambda a, b: _NpArr(  # type: ignore[attr-defined]
        np.maximum(a._data, b._data if isinstance(b, _NpArr) else b), "float32"
    )
    fake_mx.minimum = lambda a, b: _NpArr(  # type: ignore[attr-defined]
        np.minimum(a._data, b._data if isinstance(b, _NpArr) else b), "float32"
    )
    fake_mx.max = lambda a, axis=None, keepdims=False: _NpArr(  # type: ignore[attr-defined]
        np.max(a._data, axis=axis, keepdims=keepdims), "float32"
    )
    fake_mx.where = lambda cond, x, y: _NpArr(  # type: ignore[attr-defined]
        np.where(
            cond._data,
            x._data if isinstance(x, _NpArr) else x,
            y._data if isinstance(y, _NpArr) else y,
        ),
        "float32",
    )
    fake_mx.contiguous = lambda a: _NpArr(np.ascontiguousarray(a._data), a.dtype)  # type: ignore[attr-defined]
    fake_mx.eval = lambda *_args: None  # type: ignore[attr-defined]
    fake_mlx = types.ModuleType("mlx")
    fake_mlx.core = fake_mx  # type: ignore[attr-defined]
    fake_utils = types.ModuleType("mlx.utils")
    fake_utils.tree_flatten = lambda _x: []  # type: ignore[attr-defined]
    fake_utils.tree_unflatten = lambda _x: {}  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    monkeypatch.setitem(sys.modules, "mlx.utils", fake_utils)
    return fake_mx


def test_sta_config_validation_and_defaults() -> None:
    """Confirm backward-compatible defaults and strict enum/range guards."""
    cfg = ZipSRMuonConfig()
    assert cfg.ortho_precond == "none"
    assert cfg.adjust_lr_mode == "match_shape"
    assert cfg.sparse_tile_frac == 1.0
    assert cfg.sparse_tile_mode == "2d"
    assert cfg.sparse_tile_ffn_only is True
    for bad in (
        {"ortho_precond": "naive_row"},
        {"adjust_lr_mode": "double_scale"},
        {"sparse_tile_frac": 0.0},
        {"sparse_tile_frac": 1.5},
        {"sparse_tile_frac": float("nan")},
        {"sparse_tile_mode": "1d_long"},
        {"sparse_tile_ffn_only": "yes"},
    ):
        with pytest.raises(ValueError):
            ZipSRMuonConfig(**bad)


def test_aurora_diag_zero_row_safe_and_orthogonal(monkeypatch: pytest.MonkeyPatch) -> None:
    """STA-F4-1: zero rows stay exact zero (0 NaN/Inf), tall & wide stay semi-orthogonal."""
    _install_np_mlx(monkeypatch)
    rng = np.random.default_rng(7)
    for shape in ((32, 16), (16, 32)):
        raw = rng.standard_normal(shape).astype(np.float32)
        raw[0, :] = 0.0
        raw[3, :] = 1e-12
        u = _NpArr(raw, "float32")
        o_none = polar_express_ortho(u, work_dtype="float32", ortho_precond="none")
        o_aur = polar_express_ortho(u, work_dtype="float32", ortho_precond="aurora_diag")
        assert np.isfinite(o_aur._data).all()
        assert np.array_equal(o_aur._data[0, :], np.zeros(shape[1], dtype=np.float32))
        assert np.array_equal(o_aur._data[3, :], np.zeros(shape[1], dtype=np.float32))
        assert not np.array_equal(o_aur._data, o_none._data)
        active = np.delete(o_aur._data, [0, 3], axis=0)
        gram = (active.T @ active) if shape[0] > shape[1] else (active @ active.T)
        err = float(np.max(np.abs(gram - np.eye(gram.shape[0], dtype=np.float32))))
        assert err < 0.35

    zero_out = polar_express_ortho(
        _NpArr(np.zeros((16, 8), dtype=np.float32)),
        work_dtype="float32",
        ortho_precond="aurora_diag",
    )
    assert np.isfinite(zero_out._data).all() and np.all(zero_out._data == 0.0)
    assert ZipSRMuon(ortho_precond="aurora_diag").memory_summary()["sparse_age_bytes"] == 0
    with pytest.raises(ValueError, match="ortho_precond"):
        polar_express_ortho(_NpArr(np.eye(4, dtype=np.float32)), ortho_precond="bad")


def test_aurora_diag_high_rank_512x256_opnorm(monkeypatch: pytest.MonkeyPatch) -> None:
    """High-rank 512x256 stress test: op-norm <= 1.0 Stage-2 avoids sqrt(N) collapse."""
    _install_np_mlx(monkeypatch)
    rng = np.random.default_rng(20261227)
    raw = rng.standard_normal((512, 256)).astype(np.float32)
    raw[10:20, :] *= np.float32(100.0)
    raw[20:40, :] = raw[20:21, :] + np.float32(1e-3) * rng.standard_normal((20, 256)).astype(
        np.float32
    )
    zero_rows = [0, 1, 255, 511]
    raw[zero_rows, :] = 0.0
    u = _NpArr(raw, "float32")
    eye = np.eye(256, dtype=np.float32)
    for variant in ("nanochat_prebaked_1p02", "smooth_knee_8bit_1p02"):
        out = polar_express_ortho(
            u, variant=variant, work_dtype="float32", ortho_precond="aurora_diag"
        )._data
        assert np.isfinite(out).all()
        assert np.all(out[zero_rows, :] == 0.0)
        rel_err = float(np.linalg.norm(out.T @ out - eye, "fro") / math.sqrt(256.0))
        assert rel_err <= 0.25, f"{variant} high-rank err={rel_err:.4f} > 0.25"


def test_rms_matched_moonlight_identity_cap_and_wd_decoupling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """STA-F4-2: Moonlight identity, 1.50x cap, zero-grad skip, and decoupled L293 WD."""
    mx = _install_np_mlx(monkeypatch)
    shape = (4096, 14336)
    lr, wd = 0.02, 0.01
    moon_gain = 0.2 * math.sqrt(float(max(shape)))
    expected_decay = 1.0 - lr * wd
    o_full = _NpArr(np.full((4, 4), 1.0 / math.sqrt(float(max(shape))), dtype=np.float32))
    eff_moon, dec_moon = sta.resolve_muon_eff_lr_and_decay(lr, shape, o_full, "moonlight", wd, mx)
    eff_rms, dec_rms = sta.resolve_muon_eff_lr_and_decay(lr, shape, o_full, "rms_matched", wd, mx)
    assert math.isclose(eff_moon, lr * moon_gain, rel_tol=1e-6)
    assert math.isclose(eff_rms, eff_moon, rel_tol=1e-5)
    assert math.isclose(dec_moon, expected_decay, rel_tol=1e-12)
    assert math.isclose(dec_rms, expected_decay, rel_tol=1e-12)
    assert dec_moon != 1.0 - eff_moon * wd

    o_rank1 = _NpArr(np.full((4, 4), 1e-4, dtype=np.float32))
    eff_cap, dec_cap = sta.resolve_muon_eff_lr_and_decay(lr, shape, o_rank1, "rms_matched", wd, mx)
    assert math.isclose(eff_cap, lr * 1.50 * moon_gain, rel_tol=1e-6)
    assert math.isclose(dec_cap, expected_decay, rel_tol=1e-12)

    for z_val in (0.0, 1e-12):
        o_zero = _NpArr(np.full((4, 4), z_val, dtype=np.float32))
        eff_z, dec_z = sta.resolve_muon_eff_lr_and_decay(lr, shape, o_zero, "rms_matched", wd, mx)
        assert eff_z == 0.0 and math.isclose(dec_z, expected_decay, rel_tol=1e-12)


def test_sparse_tile_routing_coverage_and_ffn_gate() -> None:
    """STA-F4-4: 16.44 KiB age vectors, 128-col alignment, 4/2-step coverage, attn skip."""
    shape = (4096, 14336)
    r_age = np.zeros((shape[0],), dtype=np.uint32)
    c_age = np.zeros(((shape[1] + 127) // 128,), dtype=np.uint32)
    assert r_age.nbytes + c_age.nbytes == 16832

    assert sta.is_sparse_tile_eligible(
        "model.layers.0.mlp.gate_proj.weight", shape, ffn_only=True, frac=0.5
    )
    assert sta.is_sparse_tile_eligible(
        "model.layers.0.mlp.down_proj.weight", (14336, 4096), ffn_only=True, frac=0.5
    )
    assert not sta.is_sparse_tile_eligible(
        "model.layers.0.mlp.gate_proj.weight", shape, ffn_only=True, frac=1.0
    )
    for attn_name in (
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.attn.qkv.weight",
        "transformer.h.0.attn.c_proj.weight",
    ):
        assert not sta.is_sparse_tile_eligible(attn_name, shape, ffn_only=True, frac=0.5), attn_name
    assert not sta.is_sparse_tile_eligible(
        "model.layers.0.mlp.up_proj.weight", (128, 512), ffn_only=True, frac=0.5
    )

    seen_2d = np.zeros((256, 300), dtype=np.uint8)
    ra2, ca2 = np.zeros((256,), np.uint32), np.zeros(((300 + 127) // 128,), np.uint32)
    for step in range(4):
        ri, ci, _rl, _cl = sta.select_sparse_tile_indices(
            ra2, ca2, (256, 300), frac=0.5, mode="2d", step_idx=step
        )
        seen_2d[np.ix_(ri, ci)] = 1
    assert bool(np.all(seen_2d == 1))

    for shp in ((256, 512), (512, 256)):
        seen_1d = np.zeros(shp, dtype=np.uint8)
        ra1, ca1 = np.zeros((shp[0],), np.uint32), np.zeros(((shp[1] + 127) // 128,), np.uint32)
        for step in range(2):
            ri, ci, _rl, _cl = sta.select_sparse_tile_indices(
                ra1, ca1, shp, frac=0.5, mode="1d_short", step_idx=step
            )
            seen_1d[np.ix_(ri, ci)] = 1
        assert bool(np.all(seen_1d == 1))


def test_sparse_tile_oracle_philox_global_gid_and_unselected_zero_diff() -> None:
    """Kernel 4v oracle matches dense Kernel 4 0-bit on selected entries; unselected untouched."""
    rng = np.random.default_rng(123)
    shape = (256, 300)
    p_u16 = (rng.standard_normal(shape).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    o_full = rng.standard_normal(shape).astype(np.float32)

    # Full dense frac=1.0 is 0-bit identical to dense Kernel 4.
    r_all = np.arange(shape[0], dtype=np.int32)
    c_all = np.arange(shape[1], dtype=np.int32)
    dense_ref = step_muon_bf16_sr_writeback_cpu_ref(
        p_u16, o_full, decay=0.99, eff_lr=0.05, seed=77, step=3, n_rounds=7, use_cwd=True
    )
    sparse_full = sta.step_muon_sparse_tile_bf16_sr_writeback_cpu_ref(
        p_u16,
        o_full,
        r_all,
        c_all,
        decay=0.99,
        eff_lr=0.05,
        seed=77,
        step=3,
        n_rounds=7,
        use_cwd=True,
    )
    assert np.array_equal(sparse_full, dense_ref)

    for mode in ("2d", "1d_short"):
        ra = np.zeros((shape[0],), dtype=np.uint32)
        ca = np.zeros(((shape[1] + 127) // 128,), dtype=np.uint32)
        ri, ci, r_lut, c_lut = sta.select_sparse_tile_indices(
            ra, ca, shape, frac=0.5, mode=mode, step_idx=0
        )
        o_sub = o_full[np.ix_(ri, ci)]
        got = sta.step_muon_sparse_tile_bf16_sr_writeback_cpu_ref(
            p_u16,
            o_sub,
            r_lut,
            c_lut,
            decay=0.99,
            eff_lr=0.05,
            seed=77,
            step=3,
            n_rounds=7,
            use_cwd=True,
        )
        mask = (r_lut[:, None] >= 0) & (c_lut[None, :] >= 0)
        assert np.array_equal(got[mask], dense_ref[mask])
        assert np.array_equal(got[~mask], p_u16[~mask])


def test_kernel4v_metal_static_hygiene_and_dispatch_untouched() -> None:
    """Verify Kernel 4v uses 8/31 slots, global_gid Philox, SG-1 CWD, and bitwise copy."""
    src = METAL_PATH.read_text(encoding="utf-8")
    k4v = src.split("kernel void zipsr_muon_sparse_tile_bf16_sr_writeback_kernel", maxsplit=1)[1]
    sig = k4v.split(") {", maxsplit=1)[0]
    slots = [int(m) for m in re.findall(r"\[\[buffer\((\d+)\)\]\]", sig)]
    assert slots == list(range(8)), f"Expected 8/31 slots in Kernel 4v, got {slots}"
    for token in (
        "p_out[gid] = p_in[gid];",
        "uint global_gid = r * full_cols + c;",
        "philox4x32_7(seed_lo, seed_hi, global_gid, 0u, step_lo, step_hi, n_rounds)",
        "!((p_f32 * o_f32) > 0.0f)",
        "fp32_to_bf16_sr_u16(w_ideal, rnd.x & 0xFFFFu)",
        '[[host_name("zipsr_muon_sparse_tile_bf16_sr_wb_f32o")]]',
        '[[host_name("zipsr_muon_sparse_tile_bf16_sr_wb_bf16o")]]',
    ):
        assert token in k4v, f"Missing Kernel 4v token: {token}"
    assert (REPO_ROOT / "src" / "zipsr_mlx" / "kernels" / "metal_sparse_muon.py").is_file()
    assert (REPO_ROOT / "src" / "zipsr_mlx" / "optim" / "_muon_sparse_tile.py").is_file()
    assert not (Path(REPO_ROOT) / "src" / "zipsr_mlx" / "kernels" / "cpp_primitive").exists()
