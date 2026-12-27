# Copyright 2026 A2O Labs (Apache-2.0).
"""CPU oracle parity, SG-1 CWD, Polar Express, policy, and mock tests for ZipSR-Muon v0.1.3."""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from conftest import REPO_ROOT
from zipsr_mlx.core.muon_oracle import step_muon_bf16_sr_writeback_cpu_ref
from zipsr_mlx.core.oracle import step_muon_int8_cpu_ref
from zipsr_mlx.kernels import metal_dispatch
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


def test_muon_int8_e8m0_5x_golden_blocks() -> None:
    """Match all 5 cross-vendor INT8-RTN + UE8M0 golden blocks 0-bit."""
    raw = MUON_INT8_GOLDEN_PATH.read_bytes()
    assert hashlib.sha256(raw).hexdigest()[:16] == "804fcdf7ef44f1e6"
    data = json.loads(raw.decode("utf-8"))
    blocks = data["blocks"]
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


def test_muon_bf16_sr_cwd_20x_golden_vectors() -> None:
    """Match all 20 Philox-4x32-7 BF16-SR writeback vectors including SG-1 zero edges."""
    data = json.loads(MUON_WB_GOLDEN_PATH.read_text(encoding="utf-8"))
    vectors = data["vectors"]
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
        assert [f"0x{int(x):04x}" for x in out.reshape(-1)] == vec["expected_u16_hex"]


def test_is_muon_2d_param_whitelist_and_no_inverted_island() -> None:
    """Reject 1D/3D/4D/embeddings/norms/heads/routers while admitting dense 2D trunks."""
    src = Path(REPO_ROOT / "src" / "zipsr_mlx" / "optim" / "muon.py").read_text(encoding="utf-8")
    assert "not is_fp32_island" not in src

    assert is_muon_2d_param(["model.layers.0.self_attn.q_proj.weight"], (768, 768)) is True
    assert is_muon_2d_param(["model.layers.0.mlp.gate_proj.weight"], (2048, 768)) is True
    assert is_muon_2d_param(["transformer.h.0.mlp.c_fc.weight"], (3072, 768)) is True

    rejected = [
        (["model.layers.0.input_layernorm.weight"], (768,)),
        (["model.layers.0.mlp.experts.w1"], (8, 2048, 768)),
        (["model.layers.0.conv.weight"], (64, 64, 3, 3)),
        (["model.embed_tokens.weight"], (50257, 768)),
        (["emb.weight"], (50257, 768)),
        (["model.embed.weight"], (50257, 768)),
        (["model.embedding.weight"], (50257, 768)),
        (["lm_head.weight"], (50257, 768)),
        (["embed_out.weight"], (50257, 768)),
        (["output.weight"], (50257, 768)),
        (["model.output.weight"], (50257, 768)),
        (["model.layers.0.mlp.router.weight"], (8, 768)),
        (["model.layers.0.mlp.gate.weight"], (8, 768)),
        (["model.layers.0.mlp.shared_expert_gate.weight"], (1, 768)),
        (["model.layers.0.self_attn.q_proj.bias"], (768, 768)),
        (["model.layers.0.self_attn.q_proj.lora_a.weight"], (16, 768)),
        (["model.layers.0.norm.weight"], (768, 768)),
        (["model.embed_tokens.weight", "model.layers.0.mlp.up_proj.weight"], (768, 768)),
        (["model.layers.0.mlp.up_proj.weight"], (1, 768)),
    ]
    for paths, shape in rejected:
        assert is_muon_2d_param(paths, shape) is False, f"Should reject {paths} {shape}"


def test_muon_config_guards_and_polar_express_variants() -> None:
    """Forbid float16, unknown PE variant, and confirm two distinct prebaked/unbuffered enums."""
    cfg_default = ZipSRMuonConfig()
    assert cfg_default.polar_express_variant == "nanochat_prebaked_1p02"
    assert cfg_default.normuon_beta2 == 0.95
    assert (
        POLAR_EXPRESS_COEFFS["nanochat_prebaked_1p02"]
        != (POLAR_EXPRESS_COEFFS["paper_v5_1p01_unbuffered_last"])
    )
    assert len(POLAR_EXPRESS_COEFFS["nanochat_prebaked_1p02"]) == 5
    assert len(POLAR_EXPRESS_COEFFS["paper_v5_1p01_unbuffered_last"]) == 5
    with pytest.raises(ValueError, match="float16"):
        ZipSRMuonConfig(work_dtype="float16")
    with pytest.raises(ValueError, match="polar_express_variant"):
        ZipSRMuonConfig(polar_express_variant="double_div_bad")
    with pytest.raises(ValueError, match="seed_mode"):
        ZipSRMuonConfig(seed_mode="unknown")
    with pytest.raises(ValueError, match="normuon_dtype"):
        ZipSRMuonConfig(normuon_dtype="float16")

    # Verify Metal Kernel 4 exposes exactly 6 MLX slots (5 inputs + 1 output).
    src = inspect.getsource(metal_dispatch.get_muon_writeback_kernel)
    assert '["p_in", "o_in", "dims", "fparams", "uparams"]' in src
    assert '["p_out"]' in src


class _FakeArr:
    def __init__(self, shape: tuple[int, ...], dtype: str, nbytes: int | None = None) -> None:
        self.shape = tuple(shape)
        self.dtype = dtype
        self.size = int(np.prod(shape))
        bp = 2 if dtype in ("bfloat16", "uint16", "float16") else (1 if "8" in dtype else 4)
        self.nbytes = self.size * bp if nbytes is None else nbytes
        self.viewed: list[str] = []
        self.casted: list[str] = []

    def view(self, dt: str) -> _FakeArr:
        self.viewed.append(dt)
        return _FakeArr(self.shape, dt, self.nbytes)

    def astype(self, dt: str) -> _FakeArr:
        self.casted.append(dt)
        return _FakeArr(self.shape, dt)

    def reshape(self, shape: tuple[int, ...]) -> _FakeArr:
        return _FakeArr(shape, self.dtype, self.nbytes)


class _FakeMlxCore(types.ModuleType):
    bfloat16 = "bfloat16"
    float32 = "float32"
    float16 = "float16"
    uint16 = "uint16"
    uint32 = "uint32"
    uint8 = "uint8"
    int8 = "int8"

    def __init__(self) -> None:
        super().__init__("mlx.core")

    def array(self, vals: Any, dtype: str = "float32") -> _FakeArr:
        return _FakeArr((len(vals),), dtype)


def test_mocked_launch_muon_bf16_zero_copy_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Confirm native bf16 grad uses .view(mx.uint16) (no fp32 cast) and validates inputs."""
    fake_mx = _FakeMlxCore()
    captured: dict[str, Any] = {}

    def _fake_kernel(*, bf16_grad: bool = False) -> Any:
        captured["bf16_grad"] = bf16_grad

        def _call(**kwargs: Any) -> tuple[_FakeArr, _FakeArr, _FakeArr]:
            captured["inputs"] = kwargs["inputs"]
            captured["grid"] = kwargs["grid"]
            captured["threadgroup"] = kwargs["threadgroup"]
            return (
                _FakeArr((4, 128), "int8"),
                _FakeArr((4, 1), "uint8"),
                _FakeArr((4, 128), "uint16"),
            )

        return _call

    def _fake_wb_kernel(*, bf16_ortho: bool = False) -> Any:
        captured["bf16_ortho"] = bf16_ortho

        def _call(**kwargs: Any) -> tuple[_FakeArr]:
            captured["wb_inputs"] = kwargs["inputs"]
            return (_FakeArr((512,), "uint16"),)

        return _call

    monkeypatch.setattr(metal_dispatch, "_import_mlx", lambda: fake_mx)
    monkeypatch.setattr(metal_dispatch, "get_muon_kernel", _fake_kernel)
    monkeypatch.setattr(metal_dispatch, "get_muon_writeback_kernel", _fake_wb_kernel)

    g_bf16 = _FakeArr((4, 128), "bfloat16")
    mq = _FakeArr((4, 128), "int8")
    ms = _FakeArr((4, 1), "uint8")
    metal_dispatch.launch_muon_int8(g_bf16, mq, ms, beta=0.95)
    assert captured["bf16_grad"] is True
    assert g_bf16.viewed == ["uint16"]
    assert g_bf16.casted == []
    assert captured["grid"] == (1 * 64, 4, 1)
    assert captured["threadgroup"] == (64, 1, 1)

    with pytest.raises(ValueError, match="beta"):
        metal_dispatch.launch_muon_int8(g_bf16, mq, ms, beta=1.0)
    with pytest.raises(ValueError, match="mq_in"):
        metal_dispatch.launch_muon_int8(g_bf16, _FakeArr((4, 64), "int8"), ms)
    with pytest.raises(ValueError, match="ms_in"):
        metal_dispatch.launch_muon_int8(g_bf16, mq, _FakeArr((4, 2), "uint8"))

    o_bf16 = _FakeArr((512,), "bfloat16")
    p_u16 = _FakeArr((512,), "uint16")
    metal_dispatch.launch_muon_bf16_sr_writeback(p_u16, o_bf16, decay=0.99, eff_lr=0.01)
    assert captured["bf16_ortho"] is True
    assert o_bf16.viewed == ["uint16"]
    assert o_bf16.casted == []


def test_muon_memory_summary_shape_derived_and_state_dict_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exact shape-derived NorMuon byte accounting and strict checkpoint rejection."""
    fake_mx = _FakeMlxCore()
    fake_mlx_pkg = types.ModuleType("mlx")
    fake_utils = types.ModuleType("mlx.utils")
    fake_mx.eval = lambda *args: None  # type: ignore[attr-defined]
    fake_mlx_pkg.core = fake_mx  # type: ignore[attr-defined]
    fake_utils.tree_flatten = lambda x: []  # type: ignore[attr-defined]
    fake_utils.tree_unflatten = lambda x: {}  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx", fake_mlx_pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mx)
    monkeypatch.setitem(sys.modules, "mlx.utils", fake_utils)

    with pytest.raises(ValueError, match="float16"):
        polar_express_ortho(_FakeArr((8, 8), "float16"), work_dtype="bfloat16")
    with pytest.raises(ValueError, match="float16"):
        polar_express_ortho(_FakeArr((8, 8), "bfloat16"), work_dtype="float16")

    opt = ZipSRMuon(use_normuon=True, normuon_dtype="float32")
    opt.muon_state["w"] = (_FakeArr((768, 768), "int8"), _FakeArr((768, 6), "uint8"))
    opt.normuon_v["w"] = _FakeArr((768, 1), "float32")
    opt._muon_weight_bytes["w"] = 768 * 768 * 2
    msum = opt.memory_summary()
    assert msum["normuon_v_bytes"] == 768 * 4
    expected_bpp = 2.0 + 1.0 + (6.0 / 768.0) + (4.0 / 768.0)
    assert abs(msum["muon_2d_bytes_per_param"] - expected_bpp) < 1e-12

    # Switch to wider matrix (d=4096): NorMuon B/p MUST scale as 4/4096, never hardcoded 0.003.
    opt_wide = ZipSRMuon(use_normuon=True, normuon_dtype="float32")
    opt_wide.muon_state["w"] = (_FakeArr((4096, 4096), "int8"), _FakeArr((4096, 32), "uint8"))
    opt_wide.normuon_v["w"] = _FakeArr((4096, 1), "float32")
    opt_wide._muon_weight_bytes["w"] = 4096 * 4096 * 2
    assert (
        abs(
            opt_wide.memory_summary()["muon_2d_bytes_per_param"]
            - (3.0 + 1.0 / 128.0 + 4.0 / 4096.0)
        )
        < 1e-12
    )

    ckpt = opt.state_dict()
    opt_other = ZipSRMuon(use_normuon=False)
    with pytest.raises(ValueError, match="mismatch"):
        opt_other.load_state_dict(ckpt, strict_config=True)
    bad = dict(ckpt, meta=dict(ckpt["meta"], format="bad_format"))
    with pytest.raises(ValueError, match="header"):
        opt.load_state_dict(bad)


def test_pe_iterate_zero_inner_eval_and_compiled_wrapper(monkeypatch: pytest.MonkeyPatch) -> None:
    """WI-3: _pe_iterate and _get_compiled_pe_fn contain zero inner mx.eval and compile fixed-shape."""
    import ast

    from zipsr_mlx.optim import muon as muon_mod

    src = Path(REPO_ROOT / "src" / "zipsr_mlx" / "optim" / "muon.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for fn_name in ("_pe_iterate", "_get_compiled_pe_fn"):
        fn_node = next(
            n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == fn_name
        )
        assert not any(
            isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "eval"
            for n in ast.walk(fn_node)
        ), f"Found forbidden mx.eval inside {fn_name}"

    seen: dict[str, Any] = {"compile_calls": 0, "shapeless": None, "eval_calls": 0}

    class _Arr:
        def __init__(self, arr: np.ndarray, dt: str) -> None:
            self.arr = arr.astype(np.float32)
            self.dtype = dt
            self.shape = self.arr.shape

        @property
        def T(self) -> _Arr:
            return _Arr(self.arr.T.copy(), self.dtype)

        def astype(self, dt: str) -> _Arr:
            return _Arr(self.arr.copy(), dt)

        def __mul__(self, other: Any) -> _Arr:
            rhs = other.arr if isinstance(other, _Arr) else float(other)
            return _Arr(self.arr * rhs, "float32")

        def __rmul__(self, other: Any) -> _Arr:
            return self.__mul__(other)

        def __add__(self, other: Any) -> _Arr:
            rhs = other.arr if isinstance(other, _Arr) else float(other)
            return _Arr(self.arr + rhs, "float32")

    def _fake_compile(fn: Any, *, shapeless: bool = False) -> Any:
        seen["compile_calls"] += 1
        seen["shapeless"] = shapeless
        return fn

    fake_mx = types.SimpleNamespace(
        bfloat16="bfloat16",
        float32="float32",
        matmul=lambda a, b: _Arr(a.arr @ b.arr, a.dtype),
        compile=_fake_compile,
        eval=lambda *_args: seen.__setitem__("eval_calls", seen["eval_calls"] + 1),
    )
    muon_mod._PE_COMPILE_CACHE.clear()
    coeffs = POLAR_EXPRESS_COEFFS["nanochat_prebaked_1p02"]
    x = _Arr(np.eye(4, dtype=np.float32) * 0.5, "bfloat16")
    out1 = muon_mod._pe_iterate(x, coeffs, "bfloat16", fake_mx)
    out2 = muon_mod._pe_iterate(x, coeffs, "bfloat16", fake_mx)
    assert out1.shape == (4, 4) and out2.shape == (4, 4)
    assert seen["compile_calls"] == 1
    assert seen["shapeless"] is False
    assert seen["eval_calls"] == 0
