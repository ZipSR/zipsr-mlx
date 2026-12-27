# Copyright 2026 A2O Labs (Apache-2.0).
"""CPU unit tests for smooth_knee 8-bit/6-bit Polar Express IEEE-754 coeffs and guards."""

from __future__ import annotations

import struct
import sys
import types
from typing import Any

import numpy as np
import pytest

from zipsr_mlx.optim.muon import (
    POLAR_EXPRESS_COEFFS,
    ZipSRMuon,
    ZipSRMuonConfig,
    polar_express_ortho,
)

# Canonical SF-U1 restart=0 IEEE-754 float64 coefficients (prebaked 1.02; 4-bit omitted).
_EXPECTED_SMOOTH_KNEE_8BIT: tuple[tuple[float, float, float], ...] = (
    (5.16914933670535, -5.458679604344805, 0.7152506578368151),
    (4.220687660909013, -2.789131269816539, 0.5063764415977041),
    (2.375027047114492, -0.8977290981985204, 0.11991167167196295),
    (2.5788511291265164, -1.127670075384295, 0.09549050476844934),
    (2.2450830580065575, -1.5845122306118162, 0.3922058448115416),
)
_EXPECTED_SMOOTH_KNEE_6BIT: tuple[tuple[float, float, float], ...] = (
    (6.34646874301518, -12.843894068332762, 8.358881275785349),
    (1.7259322894870215, -0.9752680919831803, 0.16127647551032584),
    (2.138448662767934, 0.0020910318944648756, -1.5041434836500984),
    (1.4487628847153646, -1.8494137231463088, 0.7101523491141057),
    (3.5362270281033847, -1.7555261026555669, -18.020838133970628),
)


def _round_bf16_rne(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    is_nan = ((u32 & 0x7F800000) == 0x7F800000) & ((u32 & 0x007FFFFF) != 0)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = ((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)) << np.uint32(16)
    out_u32 = np.where(is_nan, np.uint32(0x7FC00000), rounded).astype(np.uint32)
    return out_u32.view(np.float32)


class _NpMlxArray:
    def __init__(self, data: np.ndarray, dtype: str) -> None:
        self._data = _round_bf16_rne(data) if dtype == "bfloat16" else data.astype(np.float32)
        self.dtype = dtype
        self.shape = tuple(self._data.shape)

    @property
    def T(self) -> _NpMlxArray:
        return _NpMlxArray(self._data.T.copy(), self.dtype)

    def astype(self, dtype: str) -> _NpMlxArray:
        return _NpMlxArray(self._data.copy(), dtype)

    def __mul__(self, other: Any) -> _NpMlxArray:
        rhs = other._data if isinstance(other, _NpMlxArray) else float(other)
        return _NpMlxArray(self._data * rhs, "float32")

    def __rmul__(self, other: Any) -> _NpMlxArray:
        return self.__mul__(other)

    def __add__(self, other: Any) -> _NpMlxArray:
        rhs = other._data if isinstance(other, _NpMlxArray) else float(other)
        return _NpMlxArray(self._data + rhs, "float32")

    def __truediv__(self, other: Any) -> _NpMlxArray:
        rhs = other._data if isinstance(other, _NpMlxArray) else float(other)
        return _NpMlxArray(self._data / rhs, "float32")


def _install_np_mlx(monkeypatch: pytest.MonkeyPatch) -> Any:
    fake_mx = types.ModuleType("mlx.core")
    fake_mx.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
    fake_mx.float32 = "float32"  # type: ignore[attr-defined]
    fake_mx.float16 = "float16"  # type: ignore[attr-defined]
    fake_mx.matmul = lambda a, b: _NpMlxArray(a._data @ b._data, a.dtype)  # type: ignore[attr-defined]
    fake_mx.sum = lambda a: _NpMlxArray(np.array(np.sum(a._data), dtype=np.float32), "float32")  # type: ignore[attr-defined]
    fake_mx.sqrt = lambda a: _NpMlxArray(np.sqrt(a._data), "float32")  # type: ignore[attr-defined]
    fake_mx.contiguous = lambda a: _NpMlxArray(np.ascontiguousarray(a._data), a.dtype)  # type: ignore[attr-defined]
    fake_mx.eval = lambda *args: None  # type: ignore[attr-defined]

    fake_mlx = types.ModuleType("mlx")
    fake_mlx.core = fake_mx  # type: ignore[attr-defined]
    fake_utils = types.ModuleType("mlx.utils")
    fake_utils.tree_flatten = lambda x: []  # type: ignore[attr-defined]
    fake_utils.tree_unflatten = lambda x: {}  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    monkeypatch.setitem(sys.modules, "mlx.utils", fake_utils)
    return fake_mx


def test_smooth_knee_30_ieee754_float64_bit_exact_and_default_lock() -> None:
    """Pin all 30/30 float64 bits for smooth_knee 8-bit/6-bit and preserve default enum."""
    assert set(POLAR_EXPRESS_COEFFS.keys()) == {
        "nanochat_prebaked_1p02",
        "paper_v5_1p01_unbuffered_last",
        "smooth_knee_8bit_1p02",
        "smooth_knee_6bit_1p02",
    }
    assert ZipSRMuonConfig().polar_express_variant == "nanochat_prebaked_1p02"
    assert ZipSRMuon().config.polar_express_variant == "nanochat_prebaked_1p02"

    checked = 0
    for name, expected in (
        ("smooth_knee_8bit_1p02", _EXPECTED_SMOOTH_KNEE_8BIT),
        ("smooth_knee_6bit_1p02", _EXPECTED_SMOOTH_KNEE_6BIT),
    ):
        actual = POLAR_EXPRESS_COEFFS[name]
        assert len(actual) == 5
        for row_act, row_exp in zip(actual, expected):
            assert len(row_act) == 3
            for v_act, v_exp in zip(row_act, row_exp):
                assert struct.pack("<d", v_act) == struct.pack("<d", v_exp)
                checked += 1
    assert checked == 30


def test_smooth_knee_forbids_4bit_and_float16(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject smooth_knee_4bit_1p02 and float16 inputs/work_dtype with ValueError."""
    _install_np_mlx(monkeypatch)
    assert "smooth_knee_4bit_1p02" not in POLAR_EXPRESS_COEFFS
    with pytest.raises(ValueError, match="polar_express_variant"):
        ZipSRMuonConfig(polar_express_variant="smooth_knee_4bit_1p02")
    with pytest.raises(ValueError, match="polar_express_variant"):
        ZipSRMuon(polar_express_variant="smooth_knee_4bit_1p02")
    u_bf16 = _NpMlxArray(np.ones((8, 8), dtype=np.float32), "bfloat16")
    with pytest.raises(ValueError, match="variant"):
        polar_express_ortho(u_bf16, variant="smooth_knee_4bit_1p02")

    u_fp16 = _NpMlxArray(np.ones((8, 8), dtype=np.float32), "float16")
    for variant in ("smooth_knee_8bit_1p02", "smooth_knee_6bit_1p02"):
        with pytest.raises(ValueError, match="float16"):
            ZipSRMuonConfig(polar_express_variant=variant, work_dtype="float16")
        with pytest.raises(ValueError, match="float16"):
            polar_express_ortho(u_fp16, variant=variant, work_dtype="bfloat16")
        with pytest.raises(ValueError, match="float16"):
            polar_express_ortho(u_bf16, variant=variant, work_dtype="float16")


def test_smooth_knee_square_wide_tall_finite_and_distinct(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run full 5-step Polar Express on square/wide/tall matrices with 0 NaN/Inf."""
    _install_np_mlx(monkeypatch)
    rng = np.random.default_rng(20261227)
    for shape in ((16, 16), (12, 24), (24, 12)):
        raw = rng.standard_normal(shape).astype(np.float32)
        for work_dtype in ("bfloat16", "float32"):
            u = _NpMlxArray(raw, work_dtype)
            o_base = polar_express_ortho(u, variant="nanochat_prebaked_1p02", work_dtype=work_dtype)
            o_8 = polar_express_ortho(u, variant="smooth_knee_8bit_1p02", work_dtype=work_dtype)
            o_6 = polar_express_ortho(u, variant="smooth_knee_6bit_1p02", work_dtype=work_dtype)
            for out in (o_8, o_6):
                assert out.shape == shape
                assert out.dtype == work_dtype
                assert np.isfinite(out._data).all()
                assert float(np.linalg.norm(out._data)) > 0.0
            assert not np.array_equal(o_8._data, o_base._data)
            assert not np.array_equal(o_6._data, o_base._data)
            assert not np.array_equal(o_8._data, o_6._data)
