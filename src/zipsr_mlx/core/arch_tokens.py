# Copyright 2026 ZipSR-MLX Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Pure-stdlib exact-segment multi-architecture routing token tables (Layer 0)."""

from __future__ import annotations

TOP_OUTPUT_PARENTS: frozenset[str] = frozenset(
    {"model", "transformer", "backbone", "language_model"}
)

NORM_SEGMENTS: frozenset[str] = frozenset(
    {
        "norm", "norm1", "norm2", "final_norm", "final_layernorm", "ln_f", "ln_1", "ln_2",
        "ln1", "ln2", "lnf", "layernorm", "layer_norm", "rmsnorm", "rms_norm",
        "input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
        "post_feedforward_layernorm", "pre_norm", "post_norm", "hc_norm", "norm_conv",
        "norm_key", "norm_query", "operator_norm", "post_operator_norm", "post_ffn_norm",
        "embedding_norm", "q_layernorm", "k_layernorm", "q_a_layernorm", "kv_a_layernorm",
        "norm_f", "enorm", "hnorm", "q_norm", "k_norm", "qk_norm", "o_norm", "g_norm",
        "attn_norm", "ffn_norm", "vlln", "per_layer_projection_norm",
        "pre_fc_norm_embedding", "pre_fc_norm_hidden",
    }
)  # fmt: skip

ISLAND_EXACT_SEGMENTS: frozenset[str] = NORM_SEGMENTS | frozenset(
    {
        "embed_tokens", "tok_embeddings", "word_embeddings", "position_embeddings",
        "embed_positions", "lm_head", "wte", "wpe", "shared", "router",
        "embed_tokens_per_layer", "ngram_embedding", "ple_embedding", "token_embedding",
        "tok_emb", "position_embedding_table", "pos_embed", "pos_emb", "pos_embedding",
        "position_embedding", "patch_embedder", "patch_embed_img", "vision_pos_embed",
        "audio_pos_embed", "spatial_pos_embed", "temporal_pos_embed", "cls_token",
        "register_tokens", "mask_token", "mask_tokens", "storage_tokens",
        "a_log", "mamba_a_log", "dt_bias", "d_skip", "in_proj_a", "in_proj_b",
        "a_proj", "b_proj", "block_inject_weight", "index_qk_proj",
        "per_layer_input_gate", "conv1d_weight",
    }
)  # fmt: skip

ISLAND_SUFFIXES: tuple[str, ...] = (
    "_norm",
    "_layernorm",
    "_rmsnorm",
    "_embed",
    "_embeddings",
    "_embedding",
    "_embedder",
)

NORM_SUFFIXES: tuple[str, ...] = ("_norm", "_layernorm", "_rmsnorm")

CONV_3D_REJECT_SEGMENTS: frozenset[str] = frozenset(
    {
        "conv", "conv1", "conv2", "conv1d", "conv2d", "conv3d", "conv_in", "conv_out",
        "dconv", "dwconv", "short_conv", "causal_conv", "depthwise_conv",
        "patch_embed", "patch_embedding", "patch_embedder", "patch_embed_img",
        "position_embedding_table", "ngram_embedding",
    }
)  # fmt: skip
CONV_3D_REJECT_PREFIXES: tuple[str, ...] = ("conv_", "dconv_", "dwconv_")
CONV_3D_REJECT_SUFFIXES: tuple[str, ...] = (
    "_conv",
    "_conv1d",
    "_conv2d",
    "_short_conv",
    "_causal_conv",
    "_dconv",
    "_dwconv",
)

MOE_CONTEXT_SEGMENTS: frozenset[str] = frozenset(
    {"switch_mlp", "experts", "routed_experts", "moe_experts", "block_sparse_moe", "sparse_moe", "moe"}
)  # fmt: skip
MOE_PARAM_LEAVES: frozenset[str] = frozenset({"bias", "scales", "biases"})

EMB_ROWV_DENY_SEGMENTS: frozenset[str] = frozenset(
    {
        "pos_embed", "position_embedding_table", "patch_embedder", "patch_embed_img",
        "pos_emb", "pos_embedding", "position_embedding", "position_embeddings",
        "embed_positions", "wpe", "spatial_pos_embed", "temporal_pos_embed",
        "vision_pos_embed", "audio_pos_embed",
    }
)  # fmt: skip

EMB_ROWV_EXACT_SEGMENTS: frozenset[str] = frozenset(
    {
        "embed_tokens",
        "tok_embeddings",
        "word_embeddings",
        "lm_head",
        "wte",
        "shared",
        "token_embedding",
        "tok_emb",
    }
)
EMB_ROWV_SUFFIXES: tuple[str, ...] = ("_embed", "_embeddings", "_embedding")

MUON_EXCLUDED_SEGMENTS: frozenset[str] = ISLAND_EXACT_SEGMENTS | frozenset(
    {
        "emb",
        "embed",
        "embedding",
        "embeddings",
        "embed_out",
        "bias",
        "lora",
        "lora_a",
        "lora_b",
        "shared_expert_gate",
    }
)
MUON_EXCLUDED_SUFFIXES: tuple[str, ...] = ISLAND_SUFFIXES

CAUTIOUS_EXEMPT_SEGMENTS: frozenset[str] = (
    EMB_ROWV_EXACT_SEGMENTS
    | EMB_ROWV_DENY_SEGMENTS
    | NORM_SEGMENTS
    | frozenset(
        {
            "router",
            "shared_expert_gate",
            "a_log",
            "mamba_a_log",
            "dt_bias",
            "d_skip",
            "bias",
            "embed_tokens_per_layer",
            "ngram_embedding",
            "ple_embedding",
            "per_layer_input_gate",
            "block_inject_weight",
            "index_qk_proj",
            "in_proj_a",
            "in_proj_b",
            "a_proj",
            "b_proj",
        }
    )
)

NON_FFN_SENSITIVE_SEGS: frozenset[str] = frozenset({"linear_attn", "ssm", "mamba", "gdn", "ple"})
ATTN_DENY_SEGS: frozenset[str] = NON_FFN_SENSITIVE_SEGS | frozenset(
    {
        "q_proj", "k_proj", "v_proj", "o_proj", "qkv", "qkv_proj",
        "wq", "wk", "wv", "wo", "wqkv", "c_attn", "attn", "self_attn",
        "attention", "out_proj",
    }
)  # fmt: skip
FFN_ALLOW_SEGS: frozenset[str] = frozenset(
    {
        "gate_proj", "up_proj", "down_proj", "gate_up_proj",
        "w1", "w2", "w3", "fc1", "fc2", "c_fc", "c_proj",
        "mlp", "ffn", "feed_forward", "wi", "wi_0", "wi_1",
    }
)  # fmt: skip
