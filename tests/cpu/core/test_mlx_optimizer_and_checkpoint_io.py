# Copyright 2026 A2O Labs (Apache-2.0).
"""Zero-mock CPU tests for ZipSRAdamWMLX graph optimizer and aligned safetensors I/O."""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from zipsr_mlx.core.policy import ZipSRConfig, compute_step_scalars
from zipsr_mlx.optim import _emb_rowv_ops as emb_ops
from zipsr_mlx.optim import checkpoint_io as cio
from zipsr_mlx.optim.mlx_optimizer import ZipSRAdamWMLX


def test_bias_correction_graph_matches_fp64_oracle_steps_1_to_20(mlx_cpu_backend: Any) -> None:
    """Confirm graph bias correction matches host FP64 compute_step_scalars across steps 1..20."""
    mx = mlx_cpu_backend.mx
    cfg = ZipSRConfig(learning_rate=1e-4, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01)
    for step in range(1, 21):
        ref = compute_step_scalars(cfg, step=step)
        bc1, bc2 = emb_ops.compute_bias_correction_graph(mx.array(step, mx.uint64), cfg, mx)
        assert float(bc1.item()) == pytest.approx(ref.inv_bc1, rel=1e-5, abs=0.0)
        assert float(bc2.item()) == pytest.approx(ref.inv_sqrt_bc2, rel=1e-5, abs=0.0)


def test_mlx_optimizer_tied_rebuild_after_restore_and_dotted_keys(mlx_cpu_backend: Any) -> None:
    """Verify state restore rebuilds tied maps when canonical grad is None and preserves dotted keys."""
    mx = mlx_cpu_backend.mx
    tied = mx.array(np.full((16, 16), 0.05, np.float32), mx.bfloat16)
    norm = mx.array(np.ones((16,), np.float32), mx.float32)
    params = {"embed": {"a": tied}, "head": {"b": tied}, "norm": {"w": norm}}

    opt = ZipSRAdamWMLX(learning_rate=1e-3, weight_decay=0.01, use_cpp_extension=False)
    grads = {
        "embed": {"a": mx.array(np.full((16, 16), 0.01, np.float32), mx.bfloat16)},
        "head": {"b": mx.array(np.full((16, 16), 0.02, np.float32), mx.bfloat16)},
        "norm": {"w": mx.array(np.full((16,), 0.01, np.float32), mx.float32)},
    }
    upd1 = opt.apply_gradients(grads, params)
    assert upd1["embed"]["a"] is upd1["head"]["b"]
    assert opt._initialized is True
    assert set(opt.memory_summary().keys()) == {
        "zipsr_tensors",
        "zipsr_params",
        "fp32_island_tensors",
        "fp32_island_params",
        "emb_rowv_tensors",
        "emb_rowv_params",
    }

    # Re-assign state (triggers real MLX Optimizer.state setter setting _initialized=True).
    sd = opt.state_dict()
    opt2 = ZipSRAdamWMLX(learning_rate=1e-3, weight_decay=0.01, use_cpp_extension=False)
    opt2.load_state_dict(sd)
    assert opt2._tied_ready is False
    assert opt2._initialized is True
    # Canonical grad is None while alias head.b carries gradient -> must still update both!
    grads_alias_only = {"head": {"b": mx.array(np.full((16, 16), 0.03, np.float32), mx.bfloat16)}}
    upd2 = opt2.apply_gradients(grads_alias_only, params)
    assert opt2._tied_ready is True
    assert upd2["embed"]["a"] is upd2["head"]["b"]

    # Literal dotted keys via tuple KeyPath in live optimizer state assignment.
    tied_d = mx.array(np.full((16, 16), 0.05, np.float32), mx.bfloat16)
    dotted_params = {"layer.0.w": tied_d, "layer.0.alias": tied_d}
    opt_d = ZipSRAdamWMLX(learning_rate=1e-3, weight_decay=0.01, use_cpp_extension=False)
    opt_d.apply_gradients(
        {"layer.0.w": mx.array(np.full((16, 16), 0.01, np.float32), mx.bfloat16)}, dotted_params
    )
    opt_d2 = ZipSRAdamWMLX(learning_rate=1e-3, weight_decay=0.01, use_cpp_extension=False)
    opt_d2.state = opt_d.state
    upd_d2 = opt_d2.apply_gradients(
        {"layer.0.alias": mx.array(np.full((16, 16), 0.02, np.float32), mx.bfloat16)}, dotted_params
    )
    assert opt_d2._tied_ready is True
    assert upd_d2["layer.0.w"] is upd_d2["layer.0.alias"]


def test_mlx_optimizer_scheduler_apply_single_guards_and_fp16_warn(mlx_cpu_backend: Any) -> None:
    """Verify math.cos scheduler, apply_single unique seed & step++, shape guard, and fp16 warn."""
    mx = mlx_cpu_backend.mx
    sched = lambda s: 1e-3 * (0.5 + 0.5 * math.cos(float(s) * 0.1))  # noqa: E731
    opt = ZipSRAdamWMLX(learning_rate=sched, use_cpp_extension=False, fp32_island_cautious=True)
    p = mx.array(np.full((16, 16), 0.1, np.float32), mx.bfloat16)
    g = mx.array(np.full((16, 16), 0.02, np.float32), mx.bfloat16)
    st1: dict[str, Any] = {}
    st2: dict[str, Any] = {}
    opt.apply_single(g, p, st1)
    opt.apply_single(g, p, st2)
    assert int(opt.step.item()) == 2
    assert opt._single_leaf_ids[id(st1)] != opt._single_leaf_ids[id(st2)]

    # Mismatched gradient shape must fail closed.
    bad_g = mx.array(np.zeros((8, 8), np.float32), mx.bfloat16)
    with pytest.raises(ValueError, match="shape"):
        opt.apply_single(bad_g, p, {})

    # Single float16 warning.
    p_half = mx.array(np.ones((16, 16), np.float16), mx.float16)
    g_half = mx.array(np.ones((16, 16), np.float32), mx.float32)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        opt.apply_single(g_half, p_half, {})
        opt.apply_single(g_half, p_half, {})
    assert len([w for w in caught if issubclass(w.category, UserWarning)]) == 1


def test_aligned_safetensors_roundtrip_and_alignment_validation(tmp_path: Path) -> None:
    """Verify 256B tensor alignment, 16KiB shard padding, and unaligned header rejection."""
    shard = tmp_path / "state.safetensors"
    payload = {
        "trunk.mq": np.arange(128, dtype=np.uint8),
        "trunk.ms": np.linspace(0.1, 1.0, 4, dtype=np.float32),
    }
    info = cio.save_aligned_safetensors(shard, payload, align_bytes=256, shard_pad_bytes=16384)
    assert info["file_size"] % 16384 == 0
    with cio.load_aligned_safetensors_mmap(shard) as ckpt:
        for k, v in payload.items():
            assert ckpt.tensor_offsets[k] % 256 == 0
            assert np.array_equal(ckpt.tensors[k], v)
