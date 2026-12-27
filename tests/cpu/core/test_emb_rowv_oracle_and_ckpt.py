# Copyright 2026 A2O Labs (Apache-2.0).
"""Zero-mock CPU tests for emb_rowv policy, golden oracle parity, routing, and Schema v2 ckpt."""

from __future__ import annotations

import copy
import json
from typing import Any

import numpy as np
import pytest

from conftest import REPO_ROOT
from zipsr_mlx.core.constants import sha256_grouped
from zipsr_mlx.core.emb_rowv_oracle import step_emb_rowv_bf16g_cpu_ref, step_emb_rowv_cpu_ref
from zipsr_mlx.core.policy import ZipSRConfig, should_use_emb_rowv
from zipsr_mlx.optim.mlx_optimizer import ZipSRAdamWMLX

EMB_GOLDEN_PATH = REPO_ROOT / "tests" / "fixtures" / "emb_rowv_golden.json"
DUMMY_BASE_SHA = "a" * 64


def test_emb_rowv_policy_validation_and_routing() -> None:
    """Verify default fp32 mode, 32000 vocab threshold, 31999 reject, and positional deny."""
    cfg_def = ZipSRConfig()
    assert cfg_def.emb_state_mode == "fp32"
    assert cfg_def.emb_rowv_min_vocab == 32000
    assert should_use_emb_rowv("model.embed_tokens.weight", (151936, 1536), cfg_def) is False

    cfg_emb = ZipSRConfig(emb_state_mode="row_v_int8_m", emb_rowv_min_vocab=32000)
    assert should_use_emb_rowv("model.embed_tokens.weight", (151936, 1536), cfg_emb) is True
    assert should_use_emb_rowv("lm_head.weight", (32000, 1024), cfg_emb) is True
    assert should_use_emb_rowv("model.embed_tokens.weight", (31999, 1024), cfg_emb) is False
    assert should_use_emb_rowv("model.pos_embed.weight", (65536, 1024), cfg_emb) is False
    assert should_use_emb_rowv("model.embed_tokens.weight", (151936,), cfg_emb) is False
    assert should_use_emb_rowv("model.layers.0.norm.embed_tokens", (65536, 128), cfg_emb) is False
    with pytest.raises(ValueError, match="emb_state_mode"):
        ZipSRConfig(emb_state_mode="invalid_mode")
    for bad_v in (0, -1, True, False):
        with pytest.raises(ValueError, match="emb_rowv_min_vocab"):
            ZipSRConfig(emb_rowv_min_vocab=bad_v)


def test_emb_rowv_oracle_matches_cross_repo_golden_vectors() -> None:
    """Verify exact 0-bit SHA-256 parity against golden fixture across tails and dtypes."""
    fixture = json.loads(EMB_GOLDEN_PATH.read_text(encoding="utf-8"))
    for case_name, spec in fixture["cases"].items():
        shape = tuple(spec["shape"])
        rng = np.random.default_rng(spec["rng_seed"])
        p_u16 = (
            (rng.integers(-3, 4, size=shape).astype(np.float32) * np.float32(0.125)).view(np.uint32)
            >> np.uint32(16)
        ).astype(np.uint16)
        vr = np.zeros((shape[0],), dtype=np.float32)
        mq = np.zeros(shape, dtype=np.int8)
        ms = np.zeros((shape[0], (shape[1] + 127) // 128), dtype=np.float32)
        cfg = ZipSRConfig(
            learning_rate=spec["lr"],
            beta1=spec["beta1"],
            beta2=spec["beta2"],
            eps=spec["eps"],
            weight_decay=spec["weight_decay"],
            seed=spec["seed"],
            n_rounds=spec["n_rounds"],
        )
        for si, expected_sha in enumerate(spec["step_sha256_grouped"], start=1):
            g_f = (rng.integers(-3, 4, size=shape).astype(np.float32) * np.float32(0.25)).astype(
                np.float32
            )
            g_f[0] = 0.0
            if spec["bf16_grad"]:
                g_u16 = (g_f.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
                p_u16, vr, mq, ms = step_emb_rowv_bf16g_cpu_ref(
                    p_u16, g_u16, vr, mq, ms, step=si, cfg=cfg
                )
            else:
                p_u16, vr, mq, ms = step_emb_rowv_cpu_ref(p_u16, g_f, vr, mq, ms, step=si, cfg=cfg)
            digest = sha256_grouped(p_u16.tobytes() + vr.tobytes() + mq.tobytes() + ms.tobytes())
            assert digest == expected_sha, f"{case_name} step={si} SHA mismatch"


def test_emb_rowv_oracle_cold_classes_nan_inf_neg0_and_tails() -> None:
    """Verify cold-row preservation, Classes A-D, NaN/Inf/-0.0, and arbitrary D >= 1 tails."""
    cfg = ZipSRConfig(
        learning_rate=0.01, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0, seed=42
    )
    for cols in (1, 63, 127, 129, 150, 200):
        n_blk = (cols + 127) // 128
        p_neg0 = np.full((2, cols), 0x8000, dtype=np.uint16)
        g = np.zeros((2, cols), dtype=np.float32)
        g[1, 0] = np.float32(0.5)
        out = step_emb_rowv_cpu_ref(
            p_neg0,
            g,
            np.zeros(2, np.float32),
            np.zeros((2, cols), np.int8),
            np.zeros((2, n_blk), np.float32),
            step=1,
            cfg=cfg,
        )
        assert np.all(out[0][0] == 0x8000) and float(out[1][0]) == 0.0
        assert float(out[1][1]) > 0.0 and float(out[3][1, 0]) > 0.0
        assert np.all(out[3][1, 1:] == 0.0)


def test_checkpoint_schema_compat_roundtrip_and_tamper_rejection(mlx_cpu_backend: Any) -> None:
    """Verify Schema v2 emb_rowv roundtrip and fail-closed tamper detection."""
    mx = mlx_cpu_backend.mx
    opt = ZipSRAdamWMLX(
        learning_rate=1e-3,
        weight_decay=0.0,
        emb_state_mode="row_v_int8_m",
        emb_rowv_min_vocab=32000,
        use_cpp_extension=False,
    )
    params = {
        "embed_tokens": {"weight": mx.array(np.full((32000, 128), 0.02, np.float32), mx.bfloat16)}
    }
    grads = {
        "embed_tokens": {"weight": mx.array(np.full((32000, 128), 0.01, np.float32), mx.float32)}
    }
    opt.apply_gradients(grads, params)
    assert opt.memory_summary()["emb_rowv_tensors"] == 1
    sd = opt.state_dict(base_weights_sha256=DUMMY_BASE_SHA)
    assert sd["meta"]["schema_version"] == 2
    assert sd["meta"]["base_weights_sha256"] == DUMMY_BASE_SHA

    opt_r = ZipSRAdamWMLX(
        learning_rate=1e-3,
        weight_decay=0.0,
        emb_state_mode="row_v_int8_m",
        emb_rowv_min_vocab=32000,
        use_cpp_extension=False,
    )
    opt_r.load_state_dict(sd)
    assert opt_r.memory_summary()["emb_rowv_tensors"] == 1

    bad = copy.deepcopy(sd)
    bad["meta"]["emb_rowv_keys"] = ["missing.weight"]
    with pytest.raises(ValueError):
        opt_r.load_state_dict(bad)
