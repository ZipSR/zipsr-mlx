# Copyright 2026 A2O Labs (Apache-2.0).
"""Zero-mock CPU tests for smooth_knee Polar Express, Aurora precond, and sparse-tile Muon."""

from __future__ import annotations

import struct

import numpy as np
import pytest

from zipsr_mlx.optim import _muon_sparse_tile as sta
from zipsr_mlx.optim.muon import (
    POLAR_EXPRESS_COEFFS,
    ZipSRMuon,
    ZipSRMuonConfig,
    polar_express_ortho,
)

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


def test_smooth_knee_ieee754_float64_bit_exact_and_no_4bit() -> None:
    """Pin all 30 float64 bits for smooth_knee 8-bit/6-bit and forbid 4-bit Muon variant."""
    assert set(POLAR_EXPRESS_COEFFS.keys()) == {
        "nanochat_prebaked_1p02",
        "paper_v5_1p01_unbuffered_last",
        "smooth_knee_8bit_1p02",
        "smooth_knee_6bit_1p02",
    }
    assert ZipSRMuonConfig().polar_express_variant == "nanochat_prebaked_1p02"
    assert ZipSRMuon().config.polar_express_variant == "nanochat_prebaked_1p02"
    with pytest.raises(ValueError, match="polar_express_variant"):
        ZipSRMuonConfig(polar_express_variant="smooth_knee_4bit_1p02")
    for name, expected in (
        ("smooth_knee_8bit_1p02", _EXPECTED_SMOOTH_KNEE_8BIT),
        ("smooth_knee_6bit_1p02", _EXPECTED_SMOOTH_KNEE_6BIT),
    ):
        for row_act, row_exp in zip(POLAR_EXPRESS_COEFFS[name], expected, strict=True):
            for v_act, v_exp in zip(row_act, row_exp, strict=True):
                assert struct.pack("<d", v_act) == struct.pack("<d", v_exp)


def test_polar_express_and_aurora_run_on_cpu_backend(mlx_cpu_backend: object) -> None:
    """Run Polar Express (default, smooth_knee_8bit, aurora_diag) via NumPy CPU backend."""
    mx = mlx_cpu_backend.mx  # type: ignore[attr-defined]
    rng = np.random.default_rng(7)
    u = mx.array(rng.standard_normal((16, 24)).astype(np.float32), dtype=mx.float32)
    for variant, precond in (
        ("nanochat_prebaked_1p02", "none"),
        ("smooth_knee_8bit_1p02", "none"),
        ("nanochat_prebaked_1p02", "aurora_diag"),
    ):
        out = polar_express_ortho(
            u, variant=variant, steps=5, work_dtype="float32", ortho_precond=precond
        )
        arr = out.as_numpy()
        assert arr.shape == (16, 24)
        assert np.all(np.isfinite(arr))


def test_sparse_tile_config_validation_and_index_selection() -> None:
    """Confirm backward-compatible defaults, enum guards, and age-balanced tile selection."""
    cfg = ZipSRMuonConfig()
    assert cfg.ortho_precond == "none"
    assert cfg.adjust_lr_mode == "match_shape"
    assert cfg.sparse_tile_frac == 1.0
    assert cfg.sparse_tile_mode == "2d"
    assert cfg.sparse_tile_ffn_only is True
    with pytest.raises(ValueError):
        ZipSRMuonConfig(ortho_precond="invalid")
    with pytest.raises(ValueError):
        ZipSRMuonConfig(adjust_lr_mode="invalid")
    with pytest.raises(ValueError):
        ZipSRMuonConfig(sparse_tile_frac=0.0)
    r_age = np.zeros(256, dtype=np.uint32)
    c_age = np.zeros(2, dtype=np.uint32)
    r_idx, c_idx, r_lut, c_lut = sta.select_sparse_tile_indices(
        r_age, c_age, (256, 256), frac=0.5, mode="2d", step_idx=0
    )
    assert len(r_idx) == 128 and len(c_idx) == 128
    assert np.sum(r_lut >= 0) == 128 and np.sum(c_lut >= 0) == 128
    assert int(np.max(r_age)) == 1
