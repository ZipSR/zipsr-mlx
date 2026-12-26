# Copyright 2026 A2O Labs (Apache-2.0).
"""Tests for Emb32/LN32 island grouping and FP64->FP32 scalar precomputation."""

from __future__ import annotations

import struct

import pytest

from zipsr_mlx.core.policy import (
    ZipSRConfig,
    compute_step_scalars,
    is_fp32_island,
    is_no_decay_param,
)


def _f32_hex(val: float) -> str:
    return f"0x{struct.unpack('<I', struct.pack('<f', val))[0]:08x}"


def test_host_fp64_scalars_match_reference_bits() -> None:
    """Confirm 1.0 - 0.9 rounds to 0x3dcccccd and lr_wd_host avoids 2^-25 dead zone."""
    cfg = ZipSRConfig(learning_rate=1e-4, beta1=0.9, beta2=0.999, weight_decay=0.01)
    sc = compute_step_scalars(cfg, step=1)
    assert _f32_hex(sc.one_m_beta1) == "0x3dcccccd"
    assert len(sc.as_fparams_list()) == 10
    small = compute_step_scalars(ZipSRConfig(learning_rate=2e-6, weight_decay=0.01), step=1)
    assert small.decay_host == 1.0  # Old 1.0 - lr*wd rounded away in FP32
    assert small.lr_wd_host > 0.0  # Factored lr_wd preserves exact sub-ULP decay


def test_config_and_step_validation_guards() -> None:
    """Verify invalid hyperparameters and step < 1 fail loudly."""
    with pytest.raises(ValueError, match="learning_rate"):
        ZipSRConfig(learning_rate=-1e-4)
    with pytest.raises(ValueError, match="betas"):
        ZipSRConfig(beta1=1.0)
    with pytest.raises(ValueError, match="eps"):
        ZipSRConfig(eps=0.0)
    with pytest.raises(ValueError, match="block_size"):
        ZipSRConfig(block_size=64)
    with pytest.raises(ValueError, match="step must be >= 1"):
        compute_step_scalars(ZipSRConfig(), step=0)


def test_emb32_ln32_island_and_no_decay_classification() -> None:
    """Verify segment-matched islands, empty shapes, and no-decay rules."""
    assert is_fp32_island("model.embed_tokens.weight", (151936, 896)) is True
    assert is_fp32_island("lm_head.weight", (151936, 896)) is True
    assert is_fp32_island("model.layers.0.input_layernorm.weight", (896,)) is True
    assert is_fp32_island("model.layers.0.mlp.gate_proj.weight", (127, 127)) is True
    assert is_fp32_island("model.layers.0.mlp.gate_proj.weight", (0, 128)) is True
    assert is_fp32_island("model.layers.0.mlp.gate_proj.weight", (4864, 896)) is False
    # Segment match must NOT false-positive on substrings like "normalized_proj".
    assert is_fp32_island("model.layers.0.normalized_proj.weight", (1024, 1024)) is False
    assert is_no_decay_param("model.layers.0.attn.q_proj.bias", (128,)) is True
    assert is_no_decay_param("model.layers.0.input_layernorm.weight", (128, 128)) is True
    assert is_no_decay_param("model.layers.0.mlp.gate_proj.weight", (128, 128)) is False


def test_moe_gate_over_256_and_non_moe_fallback_512() -> None:
    """Verify unconditional MoE .gate. protection (>256 experts) and <=512 non-MoE fallback."""
    for n_exp in (384, 512, 1024):
        assert is_fp32_island("model.layers.0.block_sparse_moe.gate.weight", (n_exp, 4096)) is True
    assert is_fp32_island("model.layers.0.switch_mlp.gate.weight", (384, 4096)) is True
    assert is_fp32_island("model.layers.0.mlp.gate.weight", (384, 4096)) is True
    assert is_fp32_island("model.layers.0.mlp.gate.weight", (640, 4096)) is False
    assert is_fp32_island("model.layers.0.mlp.gate_proj.weight", (4864, 896)) is False
    assert is_fp32_island("model.layers.0.mlp.gate_proj.weight", (256, 256)) is False
