# Copyright 2026 A2O Labs (Apache-2.0).
"""Zero-mock CPU contract tests for ZipSRAdamW using real-arithmetic NumPy oracle backend."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from zipsr_mlx.core.constants import bf16_u16_to_fp32_np
from zipsr_mlx.core.oracle import step_adamw_cpu_ref
from zipsr_mlx.core.policy import ZipSRConfig
from zipsr_mlx.optim.adamw import ZipSRAdamW


def _make_bf16_param(backend: object, shape: tuple[int, ...], seed: int) -> object:
    rng = np.random.default_rng(seed)
    vals = (rng.standard_normal(shape).astype(np.float32) * np.float32(0.05)).astype(np.float32)
    return backend.mx.array(vals, dtype=backend.mx.float32).astype(backend.mx.bfloat16)  # type: ignore[attr-defined]


def test_adamw_cpu_contract_trunk_oracle_parity_and_tied_dedup(mlx_cpu_backend: object) -> None:
    """Verify ZipSRAdamW trunk leaves match CPU oracle 0-bit and deduplicate tied weights."""
    mx = mlx_cpu_backend.mx  # type: ignore[attr-defined]
    w_trunk = _make_bf16_param(mlx_cpu_backend, (16, 16), seed=11)
    w_norm = mx.array(np.ones(16, dtype=np.float32), dtype=mx.float32)
    w_tied = _make_bf16_param(mlx_cpu_backend, (16, 16), seed=22)

    class _SimpleModel:
        def __init__(self) -> None:
            self._p = {"w": w_trunk, "norm": w_norm, "emb": w_tied, "head": w_tied}

        def trainable_parameters(self) -> dict[str, object]:
            return self._p

        def update(self, tree: dict[str, object]) -> None:
            self._p.update(tree)

    model = _SimpleModel()
    g_w = mx.array(np.full((16, 16), 0.01, dtype=np.float32), dtype=mx.float32)
    g_n = mx.array(np.full((16,), 0.02, dtype=np.float32), dtype=mx.float32)
    g_e = mx.array(np.full((16, 16), 0.03, dtype=np.float32), dtype=mx.float32)
    g_h = mx.array(np.full((16, 16), 0.04, dtype=np.float32), dtype=mx.float32)
    grads = {"w": g_w, "norm": g_n, "emb": g_e, "head": g_h}

    opt = ZipSRAdamW(learning_rate=1e-3, weight_decay=0.01, seed=42)
    p0_u16 = w_trunk.as_numpy().reshape(-1)  # type: ignore[attr-defined]
    opt.step_model(model, grads)
    assert model._p["emb"] is model._p["head"]
    summary = opt.memory_summary()
    assert summary["zipsr_tensors"] == 2  # w + deduplicated tied emb/head
    assert summary["fp32_island_tensors"] == 1
    assert summary["zipsr_params"] == 512

    from zipsr_mlx.optim._shared import stable_param_seed

    ref = step_adamw_cpu_ref(
        p0_u16,
        np.full(256, 0.01, dtype=np.float32),
        np.zeros(128, dtype=np.uint8),
        np.zeros(2, dtype=np.float32),
        np.zeros(128, dtype=np.uint8),
        np.zeros(2, dtype=np.float32),
        step=1,
        cfg=ZipSRConfig(learning_rate=1e-3, weight_decay=0.01, seed=stable_param_seed(42, "w")),
    )
    assert np.array_equal(model._p["w"].as_numpy().reshape(-1), ref[0])


def test_adamw_fp32_island_cautious_exempt_and_fp16_warning(mlx_cpu_backend: object) -> None:
    """Verify cautious exempt islands, fp32_island_cautious=True, and one-time fp16 warning."""
    mx = mlx_cpu_backend.mx  # type: ignore[attr-defined]
    w_emb = _make_bf16_param(mlx_cpu_backend, (16, 16), seed=31)
    w_norm = mx.array(np.ones(16, dtype=np.float32), dtype=mx.float32)
    w_fp16 = mx.array(np.ones((16, 16), dtype=np.float16), dtype=mx.float16)

    class _Model:
        def __init__(self) -> None:
            self._p = {"embed_tokens": w_emb, "input_layernorm": w_norm, "half_w": w_fp16}

        def trainable_parameters(self) -> dict[str, object]:
            return self._p

        def update(self, tree: dict[str, object]) -> None:
            self._p.update(tree)

    model = _Model()
    grads = {
        "embed_tokens": mx.array(np.full((16, 16), 0.1, dtype=np.float32), dtype=mx.float32),
        "input_layernorm": mx.array(np.full((16,), 0.1, dtype=np.float32), dtype=mx.float32),
        "half_w": mx.array(np.full((16, 16), 0.1, dtype=np.float32), dtype=mx.float32),
    }
    opt_c = ZipSRAdamW(learning_rate=1e-2, fp32_island_cautious=True, use_cautious=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        opt_c.step_model(model, grads)
        opt_c.step_model(model, grads)
    assert len([w for w in caught if issubclass(w.category, UserWarning)]) == 1
    assert np.all(np.isfinite(bf16_u16_to_fp32_np(model._p["embed_tokens"].as_numpy())))  # type: ignore[attr-defined]


def test_adamw_bounds_and_grad_shape_guards(mlx_cpu_backend: object) -> None:
    """Reject mismatched gradient shapes and invalid chunk sizes fail-closed."""
    mx = mlx_cpu_backend.mx  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="eval_chunk_size"):
        ZipSRAdamW(eval_chunk_size=0)
    w = _make_bf16_param(mlx_cpu_backend, (16, 16), seed=55)
    bad_g = mx.array(np.zeros((8, 8), dtype=np.float32), dtype=mx.float32)

    class _OneLeaf:
        def __init__(self) -> None:
            self._p = {"w": w}

        def trainable_parameters(self) -> dict[str, object]:
            return self._p

        def update(self, tree: dict[str, object]) -> None:
            self._p.update(tree)

    opt = ZipSRAdamW(learning_rate=1e-3)
    with pytest.raises(ValueError, match="shape"):
        opt.step_model(_OneLeaf(), {"w": bad_g})
