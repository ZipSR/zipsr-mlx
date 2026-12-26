# Copyright 2026 A2O Labs (Apache-2.0).
"""Tests for Emb32/LN32 island grouping and FP64->FP32 scalar precomputation."""

from __future__ import annotations

import struct

from zipsr_mlx.core.policy import ZipSRConfig, compute_step_scalars, is_fp32_island


def _f32_hex(val: float) -> str:
    return f"0x{struct.unpack('<I', struct.pack('<f', val))[0]:08x}"


def test_host_fp64_scalars_match_reference_bits() -> None:
    """Confirm 1.0 - 0.9 rounds to 0x3dcccccd instead of FP32 0x3dccccd0."""
    cfg = ZipSRConfig(learning_rate=1e-4, beta1=0.9, beta2=0.999, weight_decay=0.01)
    sc = compute_step_scalars(cfg, step=1)
    assert _f32_hex(sc.one_m_beta1) == "0x3dcccccd"
    assert len(sc.as_fparams_list()) == 10


def test_emb32_ln32_island_classification() -> None:
    """Verify embeddings, norms, 1D tensors, and unaligned shapes stay FP32."""
    assert is_fp32_island("model.embed_tokens.weight", (151936, 896)) is True
    assert is_fp32_island("lm_head.weight", (151936, 896)) is True
    assert is_fp32_island("model.layers.0.input_layernorm.weight", (896,)) is True
    assert is_fp32_island("model.layers.0.mlp.gate_proj.weight", (127, 127)) is True
    assert is_fp32_island("model.layers.0.mlp.gate_proj.weight", (4864, 896)) is False
