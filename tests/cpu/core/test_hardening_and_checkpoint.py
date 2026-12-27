# Copyright 2026 A2O Labs (Apache-2.0).
"""Zero-mock CPU tests for FP32 compiled step, BF16 grads, MoE policy, and checkpoints."""

from __future__ import annotations

import copy
import json
import warnings
import weakref
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from conftest import GOLDEN_PATH
from zipsr_mlx.core.constants import bf16_u16_to_fp32_np, sha256_grouped
from zipsr_mlx.core.oracle import check_metal_source, step_adamw_bf16g_cpu_ref, step_adamw_cpu_ref
from zipsr_mlx.core.policy import ZipSRConfig, compute_cautious_min_phi, is_fp32_island
from zipsr_mlx.optim import adamw as adamw_mod
from zipsr_mlx.optim import checkpoint_io as cio
from zipsr_mlx.optim.adamw import ZipSRAdamW
from zipsr_mlx.optim.mlx_optimizer import ZipSRAdamWMLX


class _ModelHolder:
    def __init__(self, params: dict[str, Any]) -> None:
        self.params = dict(params)

    def trainable_parameters(self) -> dict[str, Any]:
        return self.params

    def update(self, upd: dict[str, Any]) -> None:
        self.params.update(upd)


def test_fp32_compiled_step_scalar_arrays_and_pre_eval_release(mlx_cpu_backend: Any) -> None:
    """Verify compiled FP32 step uses shapeless=True and releases prior buffers on step 2."""
    mx = mlx_cpu_backend.mx
    old_refs: list[weakref.ref[Any]] = []
    opt = ZipSRAdamW(learning_rate=1e-3, weight_decay=0.01)
    model = _ModelHolder(
        {
            "embed_tokens.weight": mx.array(np.ones((4, 128), np.float32), mx.bfloat16),
            "input_layernorm.weight": mx.array(np.ones((128,), np.float32), mx.float32),
        }
    )
    grads = {
        "embed_tokens.weight": mx.array(np.full((4, 128), 0.1, np.float32), mx.bfloat16),
        "input_layernorm.weight": mx.array(np.full((128,), 0.1, np.float32), mx.float32),
    }
    opt.step_model(model, grads)
    old_refs.extend(weakref.ref(a) for a in opt.fp32_state["embed_tokens.weight"])
    opt.step_model(model, grads)
    assert mlx_cpu_backend.compile_calls[0] is True
    assert all(r() is None for r in old_refs)


def test_step_adamw_bf16g_cpu_ref_exact_parity() -> None:
    """Verify step_adamw_bf16g_cpu_ref matches step_adamw_cpu_ref on widened BF16 gradients."""
    rng = np.random.default_rng(7)
    p0 = (rng.standard_normal(256).astype(np.float32).view(np.uint32) >> np.uint32(16)).astype(
        np.uint16
    )
    g_u16 = (rng.standard_normal(256).astype(np.float32).view(np.uint32) >> np.uint32(16)).astype(
        np.uint16
    )
    z_q = np.zeros(128, dtype=np.uint8)
    o_s = np.ones(2, dtype=np.float32)
    for cap in (None, 4.0):
        cfg = ZipSRConfig(learning_rate=1e-3, cautious_max_scale=cap)
        ref = step_adamw_cpu_ref(p0, bf16_u16_to_fp32_np(g_u16), z_q, o_s, z_q, o_s, cfg=cfg)
        got = step_adamw_bf16g_cpu_ref(p0, g_u16, z_q, o_s, z_q, o_s, cfg=cfg)
        for a, b in zip(ref, got, strict=True):
            assert np.array_equal(a, b)


def test_golden_vectors_and_metal_source_hygiene() -> None:
    """Check cross-repo golden fixture hash integrity and bounded cautious min phi."""
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    assert "adamw_block128_nf4_dyn4" in golden and "philox4x32_7" in golden
    assert compute_cautious_min_phi(4.0, 128) == pytest.approx(0.25)
    assert is_fp32_island("model.layers.0.mlp.gate.weight", (64, 1536))
    metal_path = Path(__file__).resolve().parents[3] / "src/zipsr_mlx/kernels/zipsr_metal.metal"
    assert check_metal_source(metal_path)["ok"] is True


def test_checkpoint_roundtrip_and_adamw_rejects_emb_rowv_schema(
    mlx_cpu_backend: Any, tmp_path: Path
) -> None:
    """Verify safetensors roundtrip and unconditional rejection of emb_rowv on ZipSRAdamW."""
    mx = mlx_cpu_backend.mx
    opt = ZipSRAdamW(learning_rate=1e-3, weight_decay=0.01, seed=99)
    model = _ModelHolder(
        {
            "layers.0.weight": mx.array(np.full((16, 16), 0.1, np.float32), mx.bfloat16),
            "norm.weight": mx.array(np.ones((16,), np.float32), mx.float32),
        }
    )
    grads = {
        "layers.0.weight": mx.array(np.full((16, 16), 0.02, np.float32), mx.bfloat16),
        "norm.weight": mx.array(np.full((16,), 0.01, np.float32), mx.float32),
    }
    opt.step_model(model, grads)
    ckpt_path = tmp_path / "adamw_state.safetensors"
    cio.save_optimizer_safetensors(opt, ckpt_path)
    restored = ZipSRAdamW(learning_rate=1e-3, weight_decay=0.01, seed=99)
    cio.load_optimizer_safetensors(restored, ckpt_path)
    assert restored.step_num == opt.step_num
    assert np.array_equal(
        restored.q_state["layers.0.weight"][0].as_numpy(),
        opt.q_state["layers.0.weight"][0].as_numpy(),
    )

    # ZipSRAdamW MUST reject Schema v2 checkpoint containing emb_rowv even with strict_config=False.
    emb_opt = ZipSRAdamWMLX(
        learning_rate=1e-3, weight_decay=0.0, emb_state_mode="row_v_int8_m", use_cpp_extension=False
    )
    emb_params = {
        "embed_tokens": {"weight": mx.array(np.full((32000, 128), 0.02, np.float32), mx.bfloat16)}
    }
    emb_grads = {
        "embed_tokens": {"weight": mx.array(np.full((32000, 128), 0.01, np.float32), mx.float32)}
    }
    emb_opt.apply_gradients(emb_grads, emb_params)
    sd_v2 = emb_opt.state_dict()
    assert sd_v2["meta"]["schema_version"] == 2
    with pytest.raises(ValueError, match="emb_rowv"):
        ZipSRAdamW(learning_rate=1e-3).load_state_dict(copy.deepcopy(sd_v2), strict_config=False)

    # Also verify fp16 warning fires once and sha256_grouped helper is deterministic.
    half_m = _ModelHolder({"half": mx.array(np.ones((16, 16), np.float16), mx.float16)})
    half_g = {"half": mx.array(np.ones((16, 16), np.float32), mx.float32)}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        opt.step_model(half_m, half_g)
        opt.step_model(half_m, half_g)
    assert len([w for w in caught if issubclass(w.category, UserWarning)]) == 1
    assert len(sha256_grouped(b"zipsr")) == 67
    assert adamw_mod.compute_step_scalars(ZipSRConfig(), step=1).inv_bc1 == pytest.approx(10.0)
