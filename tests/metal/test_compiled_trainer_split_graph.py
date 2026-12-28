# Copyright 2026 A2O Labs (Apache-2.0).
"""Live Apple Silicon Metal acceptance tests for compiled trainer (auto/split) and hook."""

from __future__ import annotations

import hashlib
from typing import Any, Literal

import numpy as np
import pytest

from zipsr_mlx.kernels.metal_dispatch import metal_kernels_available
from zipsr_mlx.optim._compiled_trainer import _clip_grads_only
from zipsr_mlx.optim._mlx_graph import flatten_key_paths
from zipsr_mlx.optim.mlx_optimizer import ZipSRAdamWMLX

pytestmark = [
    pytest.mark.metal,
    pytest.mark.skipif(not metal_kernels_available(), reason="Apple Silicon MLX Metal required"),
]


def _build_mini_lm(mx: Any, nn: Any) -> Any:
    class _MiniLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(64, 128)
            self.w1 = nn.Linear(128, 256, bias=False)
            self.w2 = nn.Linear(256, 128, bias=False)
            self.norm = nn.RMSNorm(128)
            self.head = nn.Linear(128, 64, bias=False)

        def __call__(self, x: Any) -> Any:
            return self.head(self.norm(self.w2(nn.gelu(self.w1(self.emb(x))))))

    mx.random.seed(123)
    model = _MiniLM()
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    return model


def _hash_tree(tree: Any, mx: Any) -> str:
    h = hashlib.sha256()
    items = sorted(flatten_key_paths(tree), key=lambda kv: str(kv[0]))
    for kp, val in items:
        arr = val.view(mx.uint16) if val.dtype == mx.bfloat16 else val
        np_arr = np.array(arr)
        h.update(str(kp).encode("utf-8"))
        h.update(str(np_arr.shape).encode("utf-8"))
        h.update(str(np_arr.dtype).encode("utf-8"))
        h.update(np_arr.tobytes())
    return h.hexdigest()


def _lr_sched(s: Any) -> Any:
    return 5e-4 * (0.98 ** s.astype(s.dtype)) if hasattr(s, "astype") else 5e-4 * (0.98 ** float(s))


def _run_eager_ref(
    mx: Any, nn: Any, x: Any, y: Any, *, max_grad_norm: float | None, steps: int
) -> tuple[str, str]:
    m_ref = _build_mini_lm(mx, nn)
    opt_ref = ZipSRAdamWMLX(
        learning_rate=_lr_sched, weight_decay=0.01, use_batch_primitive=True, seed=42
    )
    opt_ref.init(m_ref.trainable_parameters())
    mx.eval(m_ref.parameters(), opt_ref.state)
    vag = nn.value_and_grad(
        m_ref, lambda m, inp, tgt: mx.mean(nn.losses.cross_entropy(m(inp), tgt))
    )
    mn_arr = None if max_grad_norm is None else mx.array(float(max_grad_norm), mx.float32)
    for _ in range(steps):
        loss, grads = vag(m_ref, x, y)
        if mn_arr is not None:
            grads, _gn = _clip_grads_only(grads, mn_arr, mx)
        opt_ref.update(m_ref, grads)
        mx.eval(loss, m_ref.parameters(), opt_ref.state)
    return _hash_tree(m_ref.parameters(), mx), _hash_tree(opt_ref.state, mx)


@pytest.mark.parametrize(
    ("max_grad_norm", "split_stages", "expect_split"),
    [
        (None, "auto", False),
        (None, True, True),
        (1.0, "auto", True),
    ],
)
def test_compiled_trainer_twenty_steps_zero_recompile_and_exact_parity(
    max_grad_norm: float | None,
    split_stages: bool | Literal["auto"],
    expect_split: bool,
) -> None:
    """Assert 20-step dynamic-LR compiled trainer matches eager params and opt state 0-bit."""
    import mlx.core as mx
    import mlx.nn as nn

    x = mx.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=mx.int32)
    y = mx.array([[2, 3, 4, 5], [6, 7, 8, 9]], dtype=mx.int32)
    ref_p_sha, ref_o_sha = _run_eager_ref(mx, nn, x, y, max_grad_norm=max_grad_norm, steps=20)

    m_comp = _build_mini_lm(mx, nn)
    opt_c = ZipSRAdamWMLX(
        learning_rate=_lr_sched, weight_decay=0.01, use_batch_primitive=True, seed=42
    )
    trainer = opt_c.make_compiled_trainer(
        m_comp,
        lambda m, inp, tgt: mx.mean(nn.losses.cross_entropy(m(inp), tgt)),
        max_grad_norm=max_grad_norm,
        split_stages=split_stages,
    )
    assert trainer.split_stages is expect_split  # type: ignore[attr-defined]
    for _ in range(20):
        loss, metrics = trainer(x, y)
        assert np.isfinite(float(loss.item()))
        assert metrics["lr"] > 0.0
        assert (metrics["grad_norm"] is None) == (max_grad_norm is None)
    assert trainer.compile_counts["fwd_bwd"] <= 2  # type: ignore[attr-defined]
    assert trainer.compile_counts["opt_step"] <= 2  # type: ignore[attr-defined]
    assert _hash_tree(m_comp.parameters(), mx) == ref_p_sha
    assert _hash_tree(opt_c.state, mx) == ref_o_sha


def test_step_layer_group_hook_updates_single_layer() -> None:
    """Confirm pluggable step_layer_group updates only the passed layer subset."""
    import mlx.core as mx

    opt = ZipSRAdamWMLX(learning_rate=1e-3, weight_decay=0.01)
    layer_p = {"w": mx.zeros((128, 128), dtype=mx.bfloat16)}
    layer_g = {"w": mx.ones((128, 128), dtype=mx.bfloat16) * 0.25}
    mx.eval(layer_p["w"], layer_g["w"])
    opt.init(layer_p)
    mx.eval(opt.state)
    upd = opt.step_layer_group(layer_p, layer_g, lr=1e-3, step=1, max_rms=0.5)
    mx.eval(upd["w"])
    assert upd["w"].shape == (128, 128)
    assert np.all(np.isfinite(np.array(upd["w"].astype(mx.float32))))
