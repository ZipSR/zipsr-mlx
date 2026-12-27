# Copyright 2026 A2O Labs (Apache-2.0).
"""Zero-download, zero-mock routing contracts across 7 LLM/VLM/MoE/SSM architecture families."""

from __future__ import annotations

import pytest

from zipsr_mlx.core.arch_tokens import (
    EMB_ROWV_DENY_SEGMENTS,
    NON_FFN_SENSITIVE_SEGS,
)
from zipsr_mlx.core.policy import (
    ZipSRConfig,
    is_cautious_exempt_param,
    is_fp32_island,
    is_no_decay_param,
    should_use_emb_rowv,
)
from zipsr_mlx.optim._muon_sparse_tile import is_sparse_tile_eligible
from zipsr_mlx.optim.muon import is_muon_2d_param


def test_family1_dense_qwen_routing() -> None:
    """Dense Qwen2/3: 2D trunk to Muon/ZipSR, embeddings to row_v, norms/biases to FP32."""
    cfg = ZipSRConfig(emb_state_mode="row_v_int8_m", emb_rowv_min_vocab=32000)
    assert is_muon_2d_param(["model.layers.0.self_attn.q_proj.weight"], (1536, 1536))
    assert is_muon_2d_param(["model.layers.0.mlp.gate_proj.weight"], (8960, 1536))
    assert not is_fp32_island("model.layers.0.mlp.down_proj.weight", (1536, 8960))
    assert is_fp32_island("model.layers.0.input_layernorm.weight", (1536,))
    assert is_fp32_island("model.embed_tokens.weight", (151936, 1536))
    assert should_use_emb_rowv("model.embed_tokens.weight", (151936, 1536), cfg)
    assert not is_muon_2d_param(["lm_head.weight"], (151936, 1536))
    assert is_cautious_exempt_param("model.embed_tokens.weight")


def test_family2_llama_mistral_tinyllama_32k_untied() -> None:
    """Llama-2/Mistral/TinyLlama: 32000 vocab admitted for emb_rowv; 31999 rejected."""
    cfg = ZipSRConfig(emb_state_mode="row_v_int8_m")
    assert cfg.emb_rowv_min_vocab == 32000
    assert should_use_emb_rowv("model.embed_tokens.weight", (32000, 2048), cfg)
    assert not should_use_emb_rowv("model.embed_tokens.weight", (31999, 2048), cfg)
    assert should_use_emb_rowv("lm_head.weight", (32000, 2048), cfg)
    assert not is_muon_2d_param(["model.embed_tokens.weight"], (32000, 2048))
    assert is_no_decay_param("model.layers.0.input_layernorm.weight", (2048,))


@pytest.mark.parametrize(
    "path,shape",
    [
        ("model.language_model.embed_tokens_per_layer.weight", (262144, 256)),
        ("model.ngram_embedding.weight", (128000, 512)),
        ("model.ple_embedding.weight", (65536, 256)),
        ("model.layers.0.per_layer_input_gate.weight", (256, 2560)),
        ("model.vision_tower.patch_embedder.weight", (1024, 768)),
        ("model.vision_tower.patch_embed_img.weight", (1024, 768)),
        ("model.position_embedding_table.weight", (4096, 1024)),
        ("model.pos_embed.weight", (4096, 1024)),
        ("audio_tower.conformer.conv.weight", (256, 128, 3)),
    ],
)
def test_family3_gemma4_ple_vision_audio_protection(path: str, shape: tuple[int, ...]) -> None:
    """Gemma-4 PLE, N-gram, vision patch/pos embeddings, and audio conv protected as islands."""
    assert is_fp32_island(path, shape)
    assert not is_muon_2d_param([path], shape)


@pytest.mark.parametrize("seg", sorted(EMB_ROWV_DENY_SEGMENTS))
def test_emb_rowv_deny_segments_block_positional_and_patch(seg: str) -> None:
    """Positional and patch embeddings must never route to emb_rowv even at vocab >= 32000."""
    cfg = ZipSRConfig(emb_state_mode="row_v_int8_m", emb_rowv_min_vocab=32000)
    assert not should_use_emb_rowv(f"model.{seg}.weight", (65536, 1024), cfg)


@pytest.mark.parametrize(
    "path,shape",
    [
        ("model.layers.0.linear_attn.a_log", (32,)),
        ("model.layers.0.linear_attn.dt_bias", (32,)),
        ("model.layers.0.linear_attn.in_proj_a.weight", (32, 2048)),
        ("model.layers.0.linear_attn.in_proj_b.weight", (32, 2048)),
        ("model.layers.0.linear_attn.a_proj.weight", (128, 2048)),
        ("model.layers.0.linear_attn.b_proj.weight", (128, 2048)),
        ("model.layers.0.mlp.gate.weight", (256, 2048)),
    ],
)
def test_family4_hybrid_gdn_and_256e_moe_protection(path: str, shape: tuple[int, ...]) -> None:
    """Hybrid GDN state-transition projections and routers stay FP32 / non-Muon."""
    assert is_fp32_island(path, shape)
    assert not is_muon_2d_param([path], shape)


def test_family4_moe_3d_expert_excluded_from_muon_and_sparse_tile() -> None:
    """3D MoE experts compress in 4-bit AdamW while rejected from Muon and sparse-tile."""
    exp_path = "model.layers.0.mlp.experts.switch_mlp.gate_proj.weight"
    exp_shape = (256, 2048, 512)
    assert not is_muon_2d_param([exp_path], exp_shape)
    assert not is_sparse_tile_eligible(exp_path, exp_shape, ffn_only=False, frac=0.5)


def test_family5_olmoe_and_switchglu_3d_experts() -> None:
    """OLMoE / SwitchGLU 3D expert tensors route away from Muon and sparse-tile."""
    exp_shapes = (
        ("model.layers.2.mlp.switch_mlp.gate_proj.weight", (64, 1024, 512)),
        ("model.layers.2.mlp.switch_mlp.up_proj.weight", (64, 1024, 512)),
        ("model.layers.2.mlp.switch_mlp.down_proj.weight", (64, 512, 1024)),
        ("model.layers.2.mlp.router.gate.weight", (64, 1024)),
    )
    for name, sh in exp_shapes:
        assert not is_muon_2d_param([name], sh)
        assert not is_sparse_tile_eligible(name, sh, ffn_only=False, frac=0.5)


@pytest.mark.parametrize(
    "path,shape",
    [
        ("model.layers.0.mamba.a_log", (64,)),
        ("model.layers.0.mamba.dt_bias", (64,)),
        ("model.layers.0.block_inject_weight", (1024, 1024)),
        ("model.layers.0.self_attn.index_qk_proj.weight", (128, 1024)),
        ("model.layers.0.ssm.in_proj_a.weight", (64, 1024)),
    ],
)
def test_family6_bamba_mamba2_dsa_hc_protection(path: str, shape: tuple[int, ...]) -> None:
    """Mamba2/SSM, Hyper-Connections, and DeepSeek Sparse Attention projections stay protected."""
    assert is_fp32_island(path, shape)
    assert not is_muon_2d_param([path], shape)


@pytest.mark.parametrize("seg", sorted(NON_FFN_SENSITIVE_SEGS))
def test_sparse_tile_rejects_sensitive_families_even_with_ffn_only_false(seg: str) -> None:
    """MoE/SSM/GDN/PLE/linear_attn MUST be rejected before `if not ffn_only:` check."""
    name = f"model.layers.3.{seg}.mlp.up_proj.weight"
    assert not is_sparse_tile_eligible(name, (2048, 1024), ffn_only=False, frac=0.5)
    assert is_sparse_tile_eligible(
        "model.layers.3.mlp.up_proj.weight", (2048, 1024), ffn_only=True, frac=0.5
    )


def test_family7_anti_substring_and_non_128_divisible_shapes() -> None:
    """Exact segment matching prevents false positives; non-128-divisible leaves go to FP32."""
    assert not is_fp32_island("model.layers.0.mlp.extra_projection.weight", (1024, 1024))
    assert is_muon_2d_param(["model.layers.0.mlp.extra_projection.weight"], (1024, 1024))
    assert not is_fp32_island("model.layers.0.mlp.gated_linear_out.weight", (1024, 1024))
    # Non-128-divisible shapes always fall back to FP32 island regardless of name.
    assert is_fp32_island("model.layers.0.mlp.extra_projection.weight", (100, 100))
    assert is_fp32_island("model.layers.0.mlp.tiny.weight", (32, 30))
    assert not is_muon_2d_param(["model.layers.0.mlp.tiny.weight"], (1, 128))
