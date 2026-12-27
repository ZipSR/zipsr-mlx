# Copyright 2026 A2O Labs (Apache-2.0).
"""Zero-mock CPU oracle, policy, writeback, and atomic checkpoint tests for ZipSR-Muon."""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from conftest import REPO_ROOT
from zipsr_mlx.core.muon_oracle import step_muon_bf16_sr_writeback_cpu_ref
from zipsr_mlx.core.oracle import step_muon_int8_cpu_ref
from zipsr_mlx.optim.muon import (
    POLAR_EXPRESS_COEFFS,
    ZipSRMuon,
    ZipSRMuonConfig,
    is_muon_2d_param,
    polar_express_ortho,
)

MUON_INT8_GOLDEN_PATH = REPO_ROOT / "tests" / "fixtures" / "muon_int8_e8m0_golden.json"
MUON_WB_GOLDEN_PATH = REPO_ROOT / "tests" / "fixtures" / "muon_bf16_sr_cwd_golden.json"


def _sha16(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()[:16]


def test_muon_int8_e8m0_golden_blocks() -> None:
    """Match all 5 cross-vendor INT8-RTN + UE8M0 golden blocks 0-bit."""
    raw = MUON_INT8_GOLDEN_PATH.read_bytes()
    assert hashlib.sha256(raw).hexdigest()[:16] == "804fcdf7ef44f1e6"
    blocks = json.loads(raw.decode("utf-8"))["blocks"]
    assert len(blocks) == 5
    for name, blk in blocks.items():
        g = (
            np.array([int(h, 16) for h in blk["input_u32_hex"]], dtype=np.uint32)
            .view(np.float32)
            .reshape(1, 128)
        )
        mq, ms, _upd = step_muon_int8_cpu_ref(
            g,
            np.zeros((1, 128), dtype=np.int8),
            np.full((1, 1), 127, dtype=np.uint8),
            beta=0.0,
            is_first=True,
            nesterov=False,
        )
        assert int(ms[0, 0]) == blk["e8m0_u8"], f"{name}: e8m0 mismatch"
        assert _sha16(mq.reshape(-1)) == blk["sha256_16"]["q_int8_rint"], f"{name}: q mismatch"


def test_muon_bf16_sr_cwd_golden_vectors() -> None:
    """Match all 20 Philox-4x32-7 BF16-SR writeback vectors including SG-1 zero edges."""
    vectors = json.loads(MUON_WB_GOLDEN_PATH.read_text(encoding="utf-8"))["vectors"]
    assert len(vectors) == 20
    for vec in vectors:
        shape = tuple(vec["shape"])
        p_u16 = np.array([int(h, 16) for h in vec["p_bf16_u16_hex"]], dtype=np.uint16).reshape(
            shape
        )
        if vec["o_is_bf16_u16"]:
            o_arr = np.array([int(h, 16) for h in vec["o_hex"]], dtype=np.uint16).reshape(shape)
        else:
            o_arr = (
                np.array([int(h, 16) for h in vec["o_hex"]], dtype=np.uint32)
                .view(np.float32)
                .reshape(shape)
            )
        out = step_muon_bf16_sr_writeback_cpu_ref(
            p_u16,
            o_arr,
            decay=vec["decay"],
            eff_lr=vec["eff_lr"],
            seed=int(vec["seed_hex"], 16),
            step=vec["step"],
            n_rounds=vec["n_rounds"],
            use_cwd=vec["use_cwd"],
            o_is_bf16_u16=vec["o_is_bf16_u16"],
        )
        got = hashlib.sha256(np.ascontiguousarray(out, dtype=np.uint16).tobytes()).hexdigest()
        assert got == vec["expected_sha256"], f"{vec['id']}: sha256 mismatch"


def test_is_muon_2d_param_whitelist_and_no_inverted_island() -> None:
    """Reject 1D/3D/4D/embeddings/norms/heads/routers while admitting dense 2D trunks."""
    src = Path(REPO_ROOT / "src" / "zipsr_mlx" / "optim" / "muon.py").read_text(encoding="utf-8")
    assert "not is_fp32_island" not in src
    assert is_muon_2d_param(["model.layers.0.self_attn.q_proj.weight"], (256, 256))
    assert not is_muon_2d_param(["model.embed_tokens.weight"], (32000, 256))
    assert not is_muon_2d_param(["lm_head.weight"], (32000, 256))
    assert not is_muon_2d_param(["model.layers.0.mlp.experts.gate_proj.weight"], (64, 256, 256))
    assert not is_muon_2d_param(["model.layers.0.input_layernorm.weight"], (256,))
    assert not is_muon_2d_param(["model.layers.0.mlp.gate.weight"], (64, 256))


def test_muon_config_guards_and_cpp_extension_signature() -> None:
    """Verify Polar Express float16 ban, trailing use_cpp_extension kwarg, and prebaked coeffs."""
    sig = inspect.signature(ZipSRMuon.__init__)
    params = list(sig.parameters.values())
    assert params[-1].name == "use_cpp_extension"
    assert params[-1].kind is inspect.Parameter.KEYWORD_ONLY
    assert params[-1].default is True
    assert "nanochat_prebaked_1p02" in POLAR_EXPRESS_COEFFS
    with pytest.raises(ValueError, match="float16"):
        ZipSRMuonConfig(work_dtype="float16")
    with pytest.raises(ValueError, match="ortho_steps"):
        ZipSRMuonConfig(ortho_steps=0)


def test_muon_step_model_and_atomic_load_state_dict(mlx_cpu_backend: object) -> None:
    """Run ZipSRMuon on real NumPy backend and verify corrupt checkpoint leaves 0 mutation."""
    mx = mlx_cpu_backend.mx  # type: ignore[attr-defined]
    w_q = mx.array(np.full((16, 16), 0.05, dtype=np.float32), dtype=mx.float32).astype(mx.bfloat16)
    w_norm = mx.array(np.ones((16,), dtype=np.float32), dtype=mx.float32)

    class _HybridModel:
        def __init__(self) -> None:
            self._p = {"model.layers.0.self_attn.q_proj.weight": w_q, "norm.weight": w_norm}

        def trainable_parameters(self) -> dict[str, object]:
            return self._p

        def update(self, tree: dict[str, object]) -> None:
            self._p.update(tree)

    opt = ZipSRMuon(learning_rate=0.02, aux_lr=1e-3, use_cpp_extension=False)
    assert opt.using_cpp_extension is False
    model = _HybridModel()
    grads = {
        "model.layers.0.self_attn.q_proj.weight": mx.array(
            np.full((16, 16), 0.01, dtype=np.float32), dtype=mx.float32
        ),
        "norm.weight": mx.array(np.full((16,), 0.02, dtype=np.float32), dtype=mx.float32),
    }
    opt.step_model(model, grads)
    assert opt.step_num == 1
    assert "model.layers.0.self_attn.q_proj.weight" in opt.muon_state
    good = opt.state_dict()

    # Corrupt aux section after valid muon header -> MUST raise and leave BOTH untouched.
    bad = copy.deepcopy(good)
    bad["aux"]["meta"]["schema_version"] = 999
    saved_step = opt.step_num
    saved_aux_step = opt.aux_optimizer.step_num
    with pytest.raises(ValueError):
        opt.load_state_dict(bad, strict_config=False)
    assert opt.step_num == saved_step
    assert opt.aux_optimizer.step_num == saved_aux_step

    # Reject float16 input to polar_express_ortho.
    half = mx.array(np.ones((8, 8), dtype=np.float16), dtype=mx.float16)
    with pytest.raises(ValueError, match="float16"):
        polar_express_ortho(half)
