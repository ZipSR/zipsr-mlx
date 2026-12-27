# Copyright 2026 A2O Labs (Apache-2.0).
"""Live Apple Silicon Metal tests for ZipSR-Muon C++ extension, Polar Express, and sparse tile."""

from __future__ import annotations

import numpy as np
import pytest

from zipsr_mlx.kernels.metal_dispatch import metal_kernels_available
from zipsr_mlx.optim.muon import ZipSRMuon, polar_express_ortho

pytestmark = [
    pytest.mark.metal,
    pytest.mark.skipif(not metal_kernels_available(), reason="Apple Silicon MLX Metal required"),
]


def test_metal_muon_cpp_extension_and_sparse_tile_step() -> None:
    """Assert ZipSRMuon uses compiled C++ extension when available and steps cleanly."""
    import mlx.core as mx
    import mlx.nn as nn

    mx.random.seed(13)
    model = nn.Module()
    model.q_proj = mx.random.normal((256, 256)).astype(mx.bfloat16) * 0.02
    model.up_proj = mx.random.normal((512, 256)).astype(mx.bfloat16) * 0.02
    mx.eval(model.parameters())
    grads = {
        "q_proj": mx.random.normal((256, 256)).astype(mx.bfloat16) * 0.01,
        "up_proj": mx.random.normal((512, 256)).astype(mx.bfloat16) * 0.01,
    }
    mx.eval(grads)
    opt = ZipSRMuon(
        learning_rate=0.02,
        polar_express_variant="smooth_knee_8bit_1p02",
        sparse_tile_frac=0.5,
        use_cpp_extension=True,
    )
    assert opt.using_cpp_extension is True
    opt.step_model(model, grads)
    assert opt.step_num == 1
    assert np.all(np.isfinite(np.array(model.q_proj.astype(mx.float32))))
    ortho = polar_express_ortho(grads["q_proj"], variant="smooth_knee_8bit_1p02")
    mx.eval(ortho)
    assert np.all(np.isfinite(np.array(ortho.astype(mx.float32))))
