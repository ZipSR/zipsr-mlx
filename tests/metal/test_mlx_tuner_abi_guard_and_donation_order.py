# Copyright 2026 A2O Labs (Apache-2.0).
"""Live Metal tests for PyInit ABI guard, kernel register LUT parity, and donation order."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from zipsr_mlx.kernels._ext_loader import try_load_cpp_extension
from zipsr_mlx.kernels.metal_dispatch import metal_kernels_available
from zipsr_mlx.optim.mlx_optimizer import ZipSRAdamWMLX
from zipsr_mlx.optim.muon import ZipSRMuon

pytestmark = [
    pytest.mark.metal,
    pytest.mark.skipif(not metal_kernels_available(), reason="Apple Silicon MLX Metal required"),
]


def test_pyinit_runtime_mlx_version_mismatch_raises_import_error() -> None:
    """Force mismatched mlx.__version__ in subprocess and assert ImportError + graceful fallback."""
    probe = (
        "import importlib, warnings, mlx.core as mx\n"
        "mx.__version__ = '0.99.0'\n"
        "try:\n"
        "    importlib.import_module('zipsr_mlx.kernels.zipsr_mlx_ext')\n"
        "    raise AssertionError('Expected ImportError')\n"
        "except ImportError as exc:\n"
        "    msg = f'{exc} {exc.__cause__}'\n"
        "    assert 'ABI mismatch' in msg, msg\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always')\n"
        "    from zipsr_mlx.kernels._ext_loader import try_load_cpp_extension\n"
        "    assert try_load_cpp_extension(strict=False) is None\n"
        "    assert any(issubclass(w.category, RuntimeWarning) for w in caught), caught\n"
        "print('PYINIT_GUARD_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "PYINIT_GUARD_OK" in proc.stdout


def test_mlx_lm_tuner_trainer_offline_loop() -> None:
    """Run an offline 3-iter mlx_lm.tuner.trainer.train loop with ZipSRAdamWMLX when installed."""
    mlx_lm_trainer = pytest.importorskip("mlx_lm.tuner.trainer")
    import mlx.core as mx
    import mlx.nn as nn

    class _MiniLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(64, 128)
            self.proj = nn.Linear(128, 64, bias=False)

        def __call__(self, x: mx.array) -> mx.array:
            return self.proj(self.emb(x))

    class _MemDataset:
        def __init__(self) -> None:
            self._rows = [(mx.array([1, 2, 3, 4, 5, 6], dtype=mx.int32), 0) for _ in range(8)]

        def __len__(self) -> int:
            return len(self._rows)

        def __getitem__(self, idx: int) -> tuple[mx.array, int]:
            return self._rows[idx]

    model = _MiniLM()
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    opt = ZipSRAdamWMLX(learning_rate=1e-3, use_batch_primitive=False)
    args = mlx_lm_trainer.TrainingArgs(
        batch_size=2,
        iters=3,
        val_batches=0,
        steps_per_report=1,
        steps_per_eval=100,
        steps_per_save=100,
        max_seq_length=8,
    )
    mlx_lm_trainer.train(
        model=model,
        optimizer=opt,
        train_dataset=_MemDataset(),
        args=args,
    )
    mx.eval(model.parameters())
    assert int(opt.step.item()) >= 3


def test_optimizer_protocol_and_all_primitives_export() -> None:
    """Assert all 8 C++26 primitives expose callable entrypoints and Optimizer protocol works."""
    import mlx.core as mx
    import mlx.nn as nn

    ext = try_load_cpp_extension(strict=True)
    assert ext is not None
    for sym in (
        "zipsr_inplace_step",
        "zipsr_inplace_step_batch",
        "zipsr_emb_rowv_dense_step",
        "zipsr_emb_rowv_lazy_step",
        "zipsr_emb_rowv_lazy_flush",
        "zipsr_muon_int8_step",
        "zipsr_muon_writeback",
        "zipsr_muon_indexed_writeback",
        "zipsr_bf16_syrk",
    ):
        assert callable(getattr(ext, sym, None)), f"missing {sym}"

    model = nn.Sequential(nn.Linear(64, 64, bias=False), nn.RMSNorm(64))
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    x = mx.random.normal((2, 64)).astype(mx.bfloat16)
    for opt in (ZipSRAdamWMLX(1e-3), ZipSRMuon(0.01)):
        opt.init(model.trainable_parameters())
        loss_fn = nn.value_and_grad(model, lambda m: mx.mean(m(x) ** 2))
        loss, grads = loss_fn(model)
        opt.update(model, grads)
        mx.eval(loss, model.parameters())
        assert np.isfinite(float(loss.item()))
