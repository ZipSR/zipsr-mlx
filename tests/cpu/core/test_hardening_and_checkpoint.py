# Copyright 2026 A2O Labs (Apache-2.0).
"""CPU unit tests for compiled FP32 step, BF16 grads, MoE policy, bounded cautious, fp16 warn, and checkpoints."""

from __future__ import annotations

import json
import sys
import types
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
from zipsr_mlx.kernels import metal_dispatch as md
from zipsr_mlx.optim import adamw as adamw_mod
from zipsr_mlx.optim.adamw import ZipSRAdamW


class _MockArray:
    def __init__(self, arr: Any, dtype: str = "float32") -> None:
        self.arr = np.asarray(arr)
        self.dtype = dtype
        self.shape = self.arr.shape
        self.size = int(self.arr.size)
        self.ndim = self.arr.ndim

    def reshape(self, shape: tuple[int, ...]) -> _MockArray:
        return _MockArray(self.arr.reshape(shape), self.dtype)

    def astype(self, dtype: str) -> _MockArray:
        if dtype == "float32":
            return _MockArray(self.arr.astype(np.float32), "float32")
        return _MockArray(self.arr.copy(), dtype)

    def view(self, dtype: str) -> _MockArray:
        return _MockArray(self.arr, dtype)

    def __add__(self, other: Any) -> _MockArray:
        v = other.arr if isinstance(other, _MockArray) else other
        return _MockArray(self.arr + v, self.dtype)

    def __radd__(self, other: Any) -> _MockArray:
        v = other.arr if isinstance(other, _MockArray) else other
        return _MockArray(v + self.arr, self.dtype)

    def __sub__(self, other: Any) -> _MockArray:
        v = other.arr if isinstance(other, _MockArray) else other
        return _MockArray(self.arr - v, self.dtype)

    def __rsub__(self, other: Any) -> _MockArray:
        v = other.arr if isinstance(other, _MockArray) else other
        return _MockArray(v - self.arr, self.dtype)

    def __mul__(self, other: Any) -> _MockArray:
        v = other.arr if isinstance(other, _MockArray) else other
        return _MockArray(self.arr * v, self.dtype)

    def __rmul__(self, other: Any) -> _MockArray:
        v = other.arr if isinstance(other, _MockArray) else other
        return _MockArray(v * self.arr, self.dtype)

    def __truediv__(self, other: Any) -> _MockArray:
        v = other.arr if isinstance(other, _MockArray) else other
        return _MockArray(self.arr / v, self.dtype)


def _install_rich_fake_mlx(
    monkeypatch: pytest.MonkeyPatch,
    *,
    with_compile: bool = True,
    with_float16: bool = True,
    eval_hook: Any = None,
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "compile_calls": [],
        "compiled_arg_types": [],
        "eval_calls": 0,
        "kernel_compiles": [],
        "kernel_launches": [],
    }

    def _compile(fn: Any, *, shapeless: bool = False) -> Any:
        state["compile_calls"].append({"shapeless": shapeless})

        def _wrapped(*args: Any) -> Any:
            state["compiled_arg_types"].append([type(a) for a in args[4:]])
            assert all(isinstance(a, _MockArray) and a.shape == () for a in args[4:])
            return fn(*args)

        return _wrapped

    def _eval(*args: Any) -> None:
        state["eval_calls"] += 1
        if eval_hook is not None:
            eval_hook(*args)

    def _metal_kernel(**kwargs: Any) -> Any:
        state["kernel_compiles"].append(kwargs)
        kname = kwargs["name"]

        def _launcher(**lkwargs: Any) -> tuple[Any, ...]:
            state["kernel_launches"].append({"name": kname, **lkwargs})
            ins = lkwargs["inputs"]
            return (ins[0], ins[2], ins[3], ins[4], ins[5])

        return _launcher

    ns: dict[str, Any] = {
        "bfloat16": "bfloat16",
        "float32": "float32",
        "uint16": "uint16",
        "uint8": "uint8",
        "uint32": "uint32",
        "array": lambda val, dtype="float32": _MockArray(np.asarray(val), dtype),
        "zeros": lambda shape, dtype="float32": _MockArray(
            np.zeros(shape, dtype=np.float32), dtype
        ),
        "zeros_like": lambda a: _MockArray(np.zeros_like(a.arr), a.dtype),
        "sqrt": lambda a: _MockArray(np.sqrt(np.maximum(a.arr, 0.0)), a.dtype),
        "eval": _eval,
        "fast": types.SimpleNamespace(metal_kernel=_metal_kernel),
    }
    if with_compile:
        ns["compile"] = _compile
    if with_float16:
        ns["float16"] = "float16"
    mx = types.SimpleNamespace(**ns)

    def _flatten(tree: Any, prefix: str = "") -> list[tuple[str, Any]]:
        out: list[tuple[str, Any]] = []
        for k, v in tree.items():
            key = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                out.extend(_flatten(v, key))
            else:
                out.append((key, v))
        return out

    utils = types.SimpleNamespace(tree_flatten=_flatten, tree_unflatten=dict)
    root = types.ModuleType("mlx")
    root.core = mx  # type: ignore[attr-defined]
    root.utils = utils  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx", root)
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    monkeypatch.setitem(sys.modules, "mlx.utils", utils)
    monkeypatch.setattr(md, "_import_mlx", lambda: mx)
    return state


class _SimpleModel:
    def __init__(self, params: dict[str, Any]) -> None:
        self.params = dict(params)
        self.updates: list[dict[str, Any]] = []

    def trainable_parameters(self) -> dict[str, Any]:
        return self.params

    def update(self, upd: dict[str, Any]) -> None:
        self.updates.append(upd)
        self.params.update(upd)


def test_fp32_compiled_step_scalar_arrays_shapeless_and_pre_eval_del(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify compiled FP32 step uses shapeless=True, 0-D array scalars, and pre-eval del."""
    old_refs: list[weakref.ref[Any]] = []
    dead_before_eval: list[bool] = []

    def _check_eval(*_args: Any) -> None:
        if old_refs:
            dead_before_eval.append(all(r() is None for r in old_refs))

    st = _install_rich_fake_mlx(monkeypatch, with_compile=True, eval_hook=_check_eval)
    opt = ZipSRAdamW(learning_rate=1e-3, weight_decay=0.01)
    model = _SimpleModel(
        {
            "embed_tokens.weight": _MockArray(np.ones((4, 128), dtype=np.float32), "bfloat16"),
            "input_layernorm.weight": _MockArray(np.ones((128,), dtype=np.float32), "bfloat16"),
        }
    )
    grads = {
        "embed_tokens.weight": _MockArray(np.full((4, 128), 0.1, dtype=np.float32), "bfloat16"),
        "input_layernorm.weight": _MockArray(np.full((128,), 0.1, dtype=np.float32), "bfloat16"),
    }
    opt.step_model(model, grads)
    # Track step-1 state arrays; on step 2 they must be freed BEFORE mx.eval runs.
    old_refs.extend(weakref.ref(a) for a in opt.fp32_state["embed_tokens.weight"])
    opt.step_model(model, grads)
    assert len(st["compile_calls"]) == 1
    assert st["compile_calls"][0]["shapeless"] is True
    assert len(st["compiled_arg_types"]) == 4
    assert any(dead_before_eval), "Expected old FP32 buffers released before mx.eval"


def test_bf16_grad_dual_kernel_names_and_zero_copy_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify native BF16 grad uses distinct v5_bf16g kernel and view(uint16) without thrashing."""
    st = _install_rich_fake_mlx(monkeypatch)
    for k in ("zipsr_adamw_nf4_dyn4_v5_bf16g", "zipsr_adamw_nf4_dyn4_v5_f32g"):
        md._KERNEL_CACHE.pop(k, None)
    cfg = ZipSRConfig(learning_rate=1e-3, weight_decay=0.01, cautious_max_scale=4.0)
    sc = adamw_mod.compute_step_scalars(cfg, step=1)
    p_u16 = _MockArray(np.zeros((128,), dtype=np.uint16), "uint16")
    q_st = (
        _MockArray(np.zeros((64,), dtype=np.uint8), "uint8"),
        _MockArray(np.ones((1,), dtype=np.float32), "float32"),
        _MockArray(np.zeros((64,), dtype=np.uint8), "uint8"),
        _MockArray(np.ones((1,), dtype=np.float32), "float32"),
    )
    g_bf16 = _MockArray(np.ones((128,), dtype=np.uint16), "bfloat16")
    g_f32 = _MockArray(np.ones((128,), dtype=np.float32), "float32")
    md.launch_adamw_block128(
        p_u16, g_bf16, q_st, numel=128, scalars=sc, seed=1, step=1, is_first=True, cfg=cfg
    )
    md.launch_adamw_block128(
        p_u16, g_f32, q_st, numel=128, scalars=sc, seed=1, step=1, is_first=True, cfg=cfg
    )
    assert [c["name"] for c in st["kernel_compiles"]] == [
        "zipsr_adamw_nf4_dyn4_v5_bf16g",
        "zipsr_adamw_nf4_dyn4_v5_f32g",
    ]
    assert st["kernel_launches"][0]["grid"] == (64, 1, 1)
    assert st["kernel_launches"][0]["threadgroup"] == (64, 1, 1)
    assert st["kernel_launches"][0]["inputs"][1].dtype == "uint16"
    assert st["kernel_launches"][1]["inputs"][1].dtype == "float32"
    fparams_arr = st["kernel_launches"][0]["inputs"][7].arr
    assert fparams_arr.shape == (11,)
    assert float(fparams_arr[10]) == pytest.approx(0.25)
    metal_path = Path(__file__).resolve().parents[3] / "src/zipsr_mlx/kernels/zipsr_metal.metal"
    assert check_metal_source(metal_path)["ok"] is True
    for k in ("zipsr_adamw_nf4_dyn4_v5_bf16g", "zipsr_adamw_nf4_dyn4_v5_f32g"):
        md._KERNEL_CACHE.pop(k, None)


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
        for a, b in zip(ref, got):
            assert np.array_equal(a, b)


def test_policy_moe_3d_4d_conv_output_and_callback() -> None:
    """Verify SwitchLinear 3D/4D expert alignment, conv blacklist, output head, and fp32_island_fn."""
    assert is_fp32_island("model.layers.0.mlp.switch_mlp.gate_proj.weight", (8, 128, 256)) is False
    assert is_fp32_island("model.layers.0.mlp.experts.w12", (4, 2, 128, 64)) is False
    # Total numel 1280 % 128 == 0, but per-expert 160 % 128 != 0 -> MUST enter FP32 island.
    assert is_fp32_island("model.layers.0.mlp.switch_mlp.gate_proj.weight", (8, 16, 10)) is True
    assert is_fp32_island("model.layers.0.mlp.switch_mlp.gate_proj.weight", (8, 0, 128)) is True
    assert is_fp32_island("model.conv1d.weight", (64, 128, 3)) is True
    assert is_fp32_island("backbone.short_conv.weight", (64, 128, 4)) is True
    assert is_fp32_island("vision.patch_embed.proj.weight", (768, 3, 16, 16)) is True
    # MoE context bias/scales/biases and exact "gate" router protected; 2D layer.bias preserved.
    assert is_fp32_island("model.layers.0.mlp.switch_mlp.gate_proj.bias", (8, 128)) is True
    assert is_fp32_island("model.layers.0.mlp.switch_mlp.gate_proj.scales", (8, 128)) is True
    assert is_fp32_island("model.layers.0.mlp.experts.down_proj.biases", (8, 128)) is True
    assert is_fp32_island("model.layers.0.mlp.gate.weight", (8, 2048)) is True
    assert is_fp32_island("model.layers.0.mlp.gate_proj.weight", (4864, 896)) is False
    assert is_fp32_island("model.layers.0.mlp.gate_up_proj.weight", (4096, 1024)) is False
    assert is_fp32_island("layer.bias", (2, 128)) is False
    # Tightened "output" matching: internal attention.output.dense is 4-bit; top output head is FP32.
    assert is_fp32_island("encoder.layer.0.attention.output.dense.weight", (768, 768)) is False
    assert is_fp32_island("output.weight", (32000, 1024)) is True
    assert is_fp32_island("model.output.weight", (32000, 1024)) is True
    # Callback override works on aligned tensors, but cannot bypass hard alignment safety gates.
    assert is_fp32_island("trunk.weight", (128, 128), fp32_island_fn=lambda _n, _s: True) is True
    assert is_fp32_island("embed_tokens", (128, 128), fp32_island_fn=lambda _n, _s: False) is False
    assert is_fp32_island("embed_tokens", (128, 128), fp32_island_fn=lambda _n, _s: None) is True
    assert is_fp32_island("bad.w", (127, 127), fp32_island_fn=lambda _n, _s: False) is True
    assert is_fp32_island("bad.moe", (8, 16, 10), fp32_island_fn=lambda _n, _s: False) is True


def test_tied_grads_fp32_promotion_and_path_union(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify single-path BF16 stays BF16, multi-path promotes FP32, and path union governs island/WD."""
    _install_rich_fake_mlx(monkeypatch)
    seen_launches: list[tuple[str, float]] = []

    def _fake_launch(p: Any, g: Any, state: Any, **kwargs: Any) -> tuple[Any, ...]:
        seen_launches.append((g.dtype, kwargs["scalars"].lr_wd_host))
        return (p, *state)

    monkeypatch.setattr("zipsr_mlx.optim.adamw.launch_adamw_block128", _fake_launch)

    tied_to_head = _MockArray(np.ones((2, 128), dtype=np.float32), "bfloat16")
    tied_to_bias = _MockArray(np.ones((2, 128), dtype=np.float32), "bfloat16")
    single_trunk = _MockArray(np.ones((2, 128), dtype=np.float32), "bfloat16")
    model = _SimpleModel(
        {
            "alias_w": tied_to_head,
            "lm_head.weight": tied_to_head,
            "w_tied": tied_to_bias,
            "layer.bias": tied_to_bias,
            "single_proj": single_trunk,
        }
    )
    grads = {
        "alias_w": _MockArray(np.ones((2, 128), dtype=np.float32), "bfloat16"),
        "lm_head.weight": _MockArray(np.ones((2, 128), dtype=np.float32), "bfloat16"),
        "w_tied": _MockArray(np.ones((2, 128), dtype=np.float32), "bfloat16"),
        "layer.bias": _MockArray(np.ones((2, 128), dtype=np.float32), "bfloat16"),
        "single_proj": _MockArray(np.ones((2, 128), dtype=np.float32), "bfloat16"),
    }
    opt = ZipSRAdamW(learning_rate=1e-3, weight_decay=0.05)
    opt.step_model(model, grads)
    # Secondary path "lm_head.weight" forces tied_to_head into FP32 island under key "alias_w".
    assert "alias_w" in opt.fp32_state and "alias_w" not in opt.q_state
    # Tied pair ("w_tied", "layer.bias") promotes grad to float32 AND inherits no_decay=True (lr_wd=0).
    assert seen_launches[0] == ("float32", 0.0)
    # Single-path "single_proj" preserves BF16 gradient and keeps nonzero weight decay.
    assert seen_launches[1][0] == "bfloat16" and seen_launches[1][1] > 0.0


def test_cautious_max_scale_golden_parity_exact_caps_and_validation() -> None:
    """Verify None preserves golden vector, 4.0/8.0 cap s_m=1 cleanly, and invalid caps fail."""
    assert ZipSRConfig().cautious_max_scale is None
    assert compute_cautious_min_phi(None) == pytest.approx(1.0 / 128.0)
    assert compute_cautious_min_phi(4.0) == 0.25
    assert compute_cautious_min_phi(8.0) == 0.125
    for bad in (0.5, 0.0, -2.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="cautious_max_scale"):
            ZipSRConfig(cautious_max_scale=bad)

    # Confirm default None matches frozen golden vector 0-bit.
    ga = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))["adamw_block128_nf4_dyn4"]
    rng = np.random.default_rng(20261226)
    p0 = (rng.standard_normal(256).astype(np.float32) * np.float32(0.05)).view(np.uint32)
    g0 = rng.standard_normal(256).astype(np.float32) * np.float32(0.1)
    out0 = step_adamw_cpu_ref(
        (p0 >> np.uint32(16)).astype(np.uint16),
        g0,
        np.zeros(128, dtype=np.uint8),
        np.ones(2, dtype=np.float32),
        np.zeros(128, dtype=np.uint8),
        np.ones(2, dtype=np.float32),
        cfg=ZipSRConfig(learning_rate=1e-3, weight_decay=0.0, seed=20261226),
    )
    assert sha256_grouped(b"".join(x.tobytes() for x in out0)) == ga["sha256_grouped"]

    # Sparse s_m=1 block: only lane 0 has g>0 (aligned with m_new>0); lanes 1..127 have g=0.
    p_one = np.full((128,), 0x3F80, dtype=np.uint16)  # 1.0 in BF16
    g_sparse = np.zeros((128,), dtype=np.float32)
    g_sparse[0] = 1.0
    z_q, o_s = np.zeros(64, dtype=np.uint8), np.ones(1, dtype=np.float32)
    w_unb = bf16_u16_to_fp32_np(
        step_adamw_cpu_ref(
            p_one,
            g_sparse,
            z_q,
            o_s,
            z_q,
            o_s,
            cfg=ZipSRConfig(learning_rate=1e-2, weight_decay=0.0, cautious_max_scale=None),
        )[0]
    )
    w_c8 = bf16_u16_to_fp32_np(
        step_adamw_cpu_ref(
            p_one,
            g_sparse,
            z_q,
            o_s,
            z_q,
            o_s,
            cfg=ZipSRConfig(learning_rate=1e-2, weight_decay=0.0, cautious_max_scale=8.0),
        )[0]
    )
    w_c4 = bf16_u16_to_fp32_np(
        step_adamw_cpu_ref(
            p_one,
            g_sparse,
            z_q,
            o_s,
            z_q,
            o_s,
            cfg=ZipSRConfig(learning_rate=1e-2, weight_decay=0.0, cautious_max_scale=4.0),
        )[0]
    )
    # Unbounded step ~= 1.0 - 1.28 = -0.28; cap 8.0 ~= 1.0 - 0.08 = 0.92; cap 4.0 ~= 1.0 - 0.04 = 0.96.
    assert w_unb[0] < 0.0
    assert abs(float(w_c8[0]) - 0.92) < 0.02
    assert abs(float(w_c4[0]) - 0.96) < 0.02


def test_float16_warns_once_and_handles_missing_float16_attr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify float16 fallback warns exactly once per optimizer and tolerates missing mx.float16."""
    _install_rich_fake_mlx(monkeypatch, with_float16=True)
    params = {
        f"blk{i}.w": _MockArray(np.ones((2, 128), dtype=np.float32), "float16") for i in range(4)
    }
    grads = {
        f"blk{i}.w": _MockArray(np.full((2, 128), 0.1, dtype=np.float32), "float16")
        for i in range(4)
    }
    model = _SimpleModel(params)
    opt = ZipSRAdamW(learning_rate=1e-3)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        opt.step_model(model, grads)
        opt.step_model(model, grads)
    assert len(caught) == 1
    msg = str(caught[0].message)
    assert "4 float16 parameter(s)" in msg
    assert "blk0.w, blk1.w, blk2.w" in msg
    assert "mx.bfloat16" in msg

    # Mock without mx.float16 attribute must not raise AttributeError.
    _install_rich_fake_mlx(monkeypatch, with_float16=False)
    opt2 = ZipSRAdamW(learning_rate=1e-3)
    opt2.step_model(
        _SimpleModel({"embed_tokens": _MockArray(np.ones((2, 128)), "bfloat16")}),
        {"embed_tokens": _MockArray(np.ones((2, 128)), "bfloat16")},
    )


def test_checkpoint_state_dict_roundtrip_and_fail_closed_atomicity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Schema v1 state_dict/load_state_dict round-trip and atomic rejection on corruption."""
    _install_rich_fake_mlx(monkeypatch)
    monkeypatch.setattr(
        "zipsr_mlx.optim.adamw.launch_adamw_block128", lambda p, g, st, **_kw: (p, *st)
    )
    opt = ZipSRAdamW(learning_rate=2e-4, cautious_max_scale=4.0)
    model = _SimpleModel(
        {
            "embed_tokens.weight": _MockArray(np.ones((2, 128), dtype=np.float32), "bfloat16"),
            "layers.0.proj.weight": _MockArray(np.ones((2, 128), dtype=np.float32), "bfloat16"),
        }
    )
    grads = {
        "embed_tokens.weight": _MockArray(np.full((2, 128), 0.1, dtype=np.float32), "bfloat16"),
        "layers.0.proj.weight": _MockArray(np.full((2, 128), 0.1, dtype=np.float32), "bfloat16"),
    }
    opt.step_model(model, grads)
    sd = opt.state_dict()
    assert json.loads(json.dumps(sd["meta"]))["schema_version"] == 1
    assert set(sd["tensors"].keys()) == {
        "q.layers.0.proj.weight.mq",
        "q.layers.0.proj.weight.ms",
        "q.layers.0.proj.weight.vq",
        "q.layers.0.proj.weight.vs",
        "fp32.embed_tokens.weight.w32",
        "fp32.embed_tokens.weight.m32",
        "fp32.embed_tokens.weight.v32",
    }

    restored = ZipSRAdamW(learning_rate=2e-4, cautious_max_scale=4.0)
    restored.load_state_dict(sd)
    assert restored.step_num == 1
    assert restored.learning_rate == pytest.approx(2e-4)
    assert restored.memory_summary() == opt.memory_summary()

    # Corruptions must fail closed and leave `restored` state untouched.
    bad_missing = {
        "meta": sd["meta"],
        "tensors": {k: v for k, v in sd["tensors"].items() if k != "q.layers.0.proj.weight.vs"},
    }
    with pytest.raises(ValueError, match="do not match"):
        restored.load_state_dict(bad_missing)

    bad_extra = {
        "meta": sd["meta"],
        "tensors": {**sd["tensors"], "orphan": _MockArray(np.zeros(1))},
    }
    with pytest.raises(ValueError, match="do not match"):
        restored.load_state_dict(bad_extra)

    bad_shape_meta = {
        **sd["meta"],
        "shapes": {**sd["meta"]["shapes"], "q.layers.0.proj.weight.mq": [64]},
    }
    with pytest.raises(ValueError, match="Shape mismatch"):
        restored.load_state_dict({"meta": bad_shape_meta, "tensors": sd["tensors"]})

    bad_dtype_meta = {
        **sd["meta"],
        "dtypes": {**sd["meta"]["dtypes"], "fp32.embed_tokens.weight.w32": "uint8"},
    }
    with pytest.raises(ValueError, match="Dtype mismatch"):
        restored.load_state_dict({"meta": bad_dtype_meta, "tensors": sd["tensors"]})

    other_cfg = ZipSRAdamW(learning_rate=2e-4, cautious_max_scale=8.0)
    with pytest.raises(ValueError, match="config mismatch"):
        other_cfg.load_state_dict(sd, strict_config=True)
    assert other_cfg.step_num == 0 and other_cfg.q_state == {}
    other_cfg.load_state_dict(sd, strict_config=False)
    assert other_cfg.step_num == 1 and other_cfg.memory_summary() == opt.memory_summary()
    assert restored.step_num == 1 and restored.memory_summary() == opt.memory_summary()


def test_metal_dispatch_fail_closed_on_size_and_dtype_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify launch_adamw_block128 rejects mismatched p/g/q_state sizes & dtypes before launch."""
    st = _install_rich_fake_mlx(monkeypatch)
    cfg = ZipSRConfig(learning_rate=1e-3, weight_decay=0.01)
    sc = adamw_mod.compute_step_scalars(cfg, step=1)
    p_ok = _MockArray(np.zeros((128,), dtype=np.uint16), "uint16")
    g_f32_ok = _MockArray(np.ones((128,), dtype=np.float32), "float32")
    q_ok = (
        _MockArray(np.zeros((64,), dtype=np.uint8), "uint8"),
        _MockArray(np.ones((1,), dtype=np.float32), "float32"),
        _MockArray(np.zeros((64,), dtype=np.uint8), "uint8"),
        _MockArray(np.ones((1,), dtype=np.float32), "float32"),
    )
    bad_cases: list[tuple[Any, Any, tuple[Any, ...], str]] = [
        (_MockArray(np.zeros((64,), dtype=np.uint16), "uint16"), g_f32_ok, q_ok, "p_u16 size"),
        (p_ok, _MockArray(np.ones((64,), dtype=np.float32), "float32"), q_ok, "g_in size"),
        (p_ok, _MockArray(np.ones((64,), dtype=np.uint16), "bfloat16"), q_ok, "g_in size"),
        (p_ok, g_f32_ok, (_MockArray(np.zeros((32,), dtype=np.uint8), "uint8"), *q_ok[1:]), "mq"),
        (
            p_ok,
            g_f32_ok,
            (_MockArray(np.zeros((64,), dtype=np.float32), "float32"), *q_ok[1:]),
            "mq",
        ),
        (
            p_ok,
            g_f32_ok,
            (q_ok[0], _MockArray(np.ones((2,), dtype=np.float32), "float32"), q_ok[2], q_ok[3]),
            "ms",
        ),
        (
            p_ok,
            g_f32_ok,
            (q_ok[0], q_ok[1], _MockArray(np.zeros((32,), dtype=np.uint8), "uint8"), q_ok[3]),
            "vq",
        ),
        (p_ok, g_f32_ok, (*q_ok[:3], _MockArray(np.ones((1,), dtype=np.uint8), "uint8")), "vs"),
    ]
    for p_arg, g_arg, q_arg, pat in bad_cases:
        with pytest.raises(ValueError, match=pat):
            md.launch_adamw_block128(
                p_arg, g_arg, q_arg, numel=128, scalars=sc, seed=1, step=1, is_first=True, cfg=cfg
            )
    assert len(st["kernel_launches"]) == 0


def test_optimizer_step_fail_closed_preserves_state_on_grad_or_checkpoint_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify grad-shape mismatch and resized-model checkpoint step fail closed without popping state."""
    st = _install_rich_fake_mlx(monkeypatch)
    for k in ("zipsr_adamw_nf4_dyn4_v5_bf16g", "zipsr_adamw_nf4_dyn4_v5_f32g"):
        md._KERNEL_CACHE.pop(k, None)
    opt = ZipSRAdamW(learning_rate=2e-4)
    small_model = _SimpleModel(
        {
            "layers.0.proj.weight": _MockArray(np.ones((2, 128), dtype=np.float32), "bfloat16"),
            "embed_tokens.weight": _MockArray(np.ones((2, 128), dtype=np.float32), "bfloat16"),
        }
    )
    small_grads = {
        "layers.0.proj.weight": _MockArray(np.full((2, 128), 0.1, dtype=np.float32), "bfloat16"),
        "embed_tokens.weight": _MockArray(np.full((2, 128), 0.1, dtype=np.float32), "bfloat16"),
    }
    opt.step_model(small_model, small_grads)
    sd = opt.state_dict()
    launches_after_step1 = len(st["kernel_launches"])

    # (a) Grad shape mismatch on trunk and on FP32 island keeps cached state & step_num intact.
    orig_q = opt.q_state["layers.0.proj.weight"]
    orig_fp32 = opt.fp32_state["embed_tokens.weight"]
    bad_trunk_g = {
        "layers.0.proj.weight": _MockArray(np.ones((1, 128), dtype=np.float32), "bfloat16"),
        "embed_tokens.weight": small_grads["embed_tokens.weight"],
    }
    with pytest.raises(ValueError, match="Gradient shape mismatch"):
        opt.step_model(small_model, bad_trunk_g)
    assert opt.q_state["layers.0.proj.weight"] is orig_q
    assert opt.fp32_state["embed_tokens.weight"] is orig_fp32
    assert opt.step_num == 1

    bad_fp32_g = {
        "layers.0.proj.weight": small_grads["layers.0.proj.weight"],
        "embed_tokens.weight": _MockArray(np.ones((4, 128), dtype=np.float32), "bfloat16"),
    }
    with pytest.raises(ValueError, match="Gradient shape mismatch"):
        opt.step_model(small_model, bad_fp32_g)
    assert opt.fp32_state["embed_tokens.weight"] is orig_fp32
    assert opt.step_num == 1

    # (b) Valid Schema v1 checkpoint from small model loaded and stepped on larger same-name model.
    restored = ZipSRAdamW(learning_rate=2e-4)
    restored.load_state_dict(sd)
    saved_q = restored.q_state["layers.0.proj.weight"]
    saved_fp32 = restored.fp32_state["embed_tokens.weight"]
    big_trunk_model = _SimpleModel(
        {
            "layers.0.proj.weight": _MockArray(np.ones((4, 128), dtype=np.float32), "bfloat16"),
            "embed_tokens.weight": _MockArray(np.ones((2, 128), dtype=np.float32), "bfloat16"),
        }
    )
    big_trunk_grads = {
        "layers.0.proj.weight": _MockArray(np.ones((4, 128), dtype=np.float32), "bfloat16"),
        "embed_tokens.weight": small_grads["embed_tokens.weight"],
    }
    with pytest.raises(ValueError, match="Cached q_state"):
        restored.step_model(big_trunk_model, big_trunk_grads)
    assert restored.q_state["layers.0.proj.weight"] is saved_q
    assert restored.fp32_state["embed_tokens.weight"] is saved_fp32
    assert restored.step_num == 1

    big_fp32_model = _SimpleModel(
        {
            "embed_tokens.weight": _MockArray(np.ones((4, 128), dtype=np.float32), "bfloat16"),
        }
    )
    big_fp32_grads = {
        "embed_tokens.weight": _MockArray(np.ones((4, 128), dtype=np.float32), "bfloat16"),
    }
    with pytest.raises(ValueError, match="Cached fp32_state"):
        restored.step_model(big_fp32_model, big_fp32_grads)
    assert restored.fp32_state["embed_tokens.weight"] is saved_fp32
    assert restored.step_num == 1
    assert len(st["kernel_launches"]) == launches_after_step1 + 1


def test_policy_rejects_bool_cautious_and_extended_conv_and_shared_expert_gate() -> None:
    """Verify bool cautious_max_scale is rejected and extended conv / shared_expert_gate stay FP32."""
    for bad_bool in (True, False):
        with pytest.raises(ValueError, match="cautious_max_scale"):
            ZipSRConfig(cautious_max_scale=bad_bool)
        with pytest.raises(ValueError, match="cautious_max_scale"):
            compute_cautious_min_phi(bad_bool)

    conv_names = (
        "model.conv1.weight",
        "model.conv2.weight",
        "encoder.conv_in.weight",
        "decoder.conv_out.weight",
        "block.dconv.weight",
        "block.dwconv.weight",
        "stem.conv_proj.weight",
        "stem.dconv_layer.weight",
        "stem.dwconv_0.weight",
        "stem.layer_dwconv.weight",
    )
    for name in conv_names:
        assert is_fp32_island(name, (64, 3, 128)) is True
        assert is_fp32_island(name, (64, 3, 4, 128)) is True

    assert is_fp32_island("model.layers.0.mlp.shared_expert_gate.weight", (1, 512)) is True
    assert is_fp32_island("model.layers.0.mlp.shared_expert_gate.weight", (512, 512)) is True
    assert is_fp32_island("model.layers.0.mlp.switch_mlp.gate_proj.weight", (4, 16, 128)) is False
