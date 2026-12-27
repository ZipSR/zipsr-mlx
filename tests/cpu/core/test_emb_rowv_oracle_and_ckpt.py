# Copyright 2026 A2O Labs (Apache-2.0).
"""CPU unit tests for emb_rowv policy, golden oracle parity, optimizer routing, and checkpoint v2."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from conftest import REPO_ROOT
from zipsr_mlx.core.constants import sha256_grouped
from zipsr_mlx.core.emb_rowv_oracle import step_emb_rowv_bf16g_cpu_ref, step_emb_rowv_cpu_ref
from zipsr_mlx.core.policy import ZipSRConfig, compute_step_scalars, should_use_emb_rowv
from zipsr_mlx.kernels import metal_dispatch as md
from zipsr_mlx.optim import checkpoint as ckpt_mod
from zipsr_mlx.optim import checkpoint_io as cio
from zipsr_mlx.optim.adamw import ZipSRAdamW
from zipsr_mlx.optim.mlx_optimizer import ZipSRAdamWMLX

EMB_GOLDEN_PATH = REPO_ROOT / "tests" / "fixtures" / "emb_rowv_golden.json"
FAKE_BASE_SHA = "a" * 64


class _EmbFakeArray:
    def __init__(self, arr: Any, dtype: str = "float32") -> None:
        self.arr = np.asarray(arr)
        self.dtype = dtype
        self.shape = self.arr.shape
        self.size = int(self.arr.size)
        self.ndim = self.arr.ndim

    def reshape(self, shape: tuple[int, ...]) -> _EmbFakeArray:
        return _EmbFakeArray(self.arr.reshape(shape), self.dtype)

    def astype(self, dtype: str) -> _EmbFakeArray:
        dt_map = {"float32": np.float32, "uint32": np.uint32, "uint64": np.uint64, "int8": np.int8}
        if dtype in dt_map:
            return _EmbFakeArray(self.arr.astype(dt_map[dtype]), dtype)
        return _EmbFakeArray(self.arr.copy(), dtype)

    def view(self, dtype: str) -> _EmbFakeArray:
        return _EmbFakeArray(self.arr, dtype)

    def item(self) -> Any:
        return self.arr.item()

    def _raw(self, other: Any) -> Any:
        return other.arr if isinstance(other, _EmbFakeArray) else other

    def __add__(self, other: Any) -> _EmbFakeArray:
        return _EmbFakeArray(self.arr + self._raw(other), self.dtype)

    def __radd__(self, other: Any) -> _EmbFakeArray:
        return _EmbFakeArray(self._raw(other) + self.arr, self.dtype)

    def __sub__(self, other: Any) -> _EmbFakeArray:
        return _EmbFakeArray(self.arr - self._raw(other), self.dtype)

    def __rsub__(self, other: Any) -> _EmbFakeArray:
        return _EmbFakeArray(self._raw(other) - self.arr, self.dtype)

    def __mul__(self, other: Any) -> _EmbFakeArray:
        return _EmbFakeArray(self.arr * self._raw(other), self.dtype)

    def __rmul__(self, other: Any) -> _EmbFakeArray:
        return _EmbFakeArray(self._raw(other) * self.arr, self.dtype)

    def __truediv__(self, other: Any) -> _EmbFakeArray:
        return _EmbFakeArray(self.arr / self._raw(other), self.dtype)

    def __floordiv__(self, other: Any) -> _EmbFakeArray:
        return _EmbFakeArray(self.arr // self._raw(other), self.dtype)

    def __eq__(self, other: Any) -> Any:
        return _EmbFakeArray(self.arr == self._raw(other), "bool")

    def __gt__(self, other: Any) -> Any:
        return _EmbFakeArray(self.arr > self._raw(other), "bool")


def _install_emb_fake_mlx(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    tracker: dict[str, Any] = {"eval_calls": 0, "kernel_launches": [], "cpp_emb_calls": []}

    def _eval(*_args: Any) -> None:
        tracker["eval_calls"] += 1

    def _metal_kernel(**kwargs: Any) -> Any:
        kname = kwargs["name"]

        def _launcher(**lkwargs: Any) -> tuple[Any, ...]:
            tracker["kernel_launches"].append({"name": kname, **lkwargs})
            ins = lkwargs["inputs"]
            if "emb_rowv" in kname:
                return (ins[0], ins[2], ins[3], ins[4])
            return (ins[0], ins[2], ins[3], ins[4], ins[5])

        return _launcher

    def _zeros(shape: tuple[int, ...], dtype: str = "float32") -> _EmbFakeArray:
        np_dt = np.int8 if dtype == "int8" else np.float32
        return _EmbFakeArray(np.zeros(shape, dtype=np_dt), dtype)

    mx = types.SimpleNamespace(
        bfloat16="bfloat16",
        float32="float32",
        int8="int8",
        uint16="uint16",
        uint8="uint8",
        uint32="uint32",
        uint64="uint64",
        array=lambda val, dtype="float32": _EmbFakeArray(np.asarray(val), dtype),
        zeros=_zeros,
        zeros_like=lambda a: _EmbFakeArray(np.zeros_like(a.arr), a.dtype),
        sqrt=lambda a: _EmbFakeArray(np.sqrt(np.maximum(a.arr, 0.0)), a.dtype),
        power=lambda a, b: _EmbFakeArray(np.power(a.arr, b.arr), a.dtype),
        maximum=lambda a, b: _EmbFakeArray(np.maximum(a.arr, b.arr), a.dtype),
        stack=lambda items: _EmbFakeArray(np.stack([x.arr for x in items]), items[0].dtype),
        eval=_eval,
        fast=types.SimpleNamespace(metal_kernel=_metal_kernel),
    )
    root = types.ModuleType("mlx")
    root.core = mx  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx", root)
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    monkeypatch.setattr(md, "_import_mlx", lambda: mx)
    md._KERNEL_CACHE.clear()
    return tracker


def test_emb_rowv_policy_validation_and_routing() -> None:
    """Verify default fp32 preservation, vocab threshold, norm/conv rejection, and bad configs."""
    cfg_def = ZipSRConfig()
    assert cfg_def.emb_state_mode == "fp32"
    assert cfg_def.emb_rowv_min_vocab == 32768
    assert should_use_emb_rowv("model.embed_tokens.weight", (151936, 1536), cfg_def) is False

    cfg_emb = ZipSRConfig(emb_state_mode="row_v_int8_m", emb_rowv_min_vocab=32768)
    assert should_use_emb_rowv("model.embed_tokens.weight", (151936, 1536), cfg_emb) is True
    assert should_use_emb_rowv("lm_head.weight", (32768, 1024), cfg_emb) is True
    assert should_use_emb_rowv("model.embed_tokens.weight", (32767, 1024), cfg_emb) is False
    assert should_use_emb_rowv("model.embed_tokens.weight", (151936,), cfg_emb) is False
    assert should_use_emb_rowv("model.embed_tokens.bias", (151936, 16), cfg_emb) is False
    assert should_use_emb_rowv("model.layers.0.norm.embed_tokens", (65536, 128), cfg_emb) is False
    assert should_use_emb_rowv("model.conv1d.embed_tokens", (65536, 128), cfg_emb) is False
    assert (
        should_use_emb_rowv("model.layers.0.mlp.gate_proj.weight", (65536, 128), cfg_emb) is False
    )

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
        # Row 0 stays bit-exact -0.0; row 1 block 0 updates and untouched tail blocks stay 0.0.
        assert np.all(out[0][0] == 0x8000) and float(out[1][0]) == 0.0
        assert float(out[1][1]) > 0.0 and float(out[3][1, 0]) > 0.0
        assert np.all(out[3][1, 1:] == 0.0)

    # Class A: g^2 underflows to 0.0 in FP32 while g != 0 -> MUST NOT exit cold.
    pm = np.full((1, 128), 0x21E3, dtype=np.uint16)
    g_sub = np.full((1, 128), 0x19C6, dtype=np.uint16)
    oa = step_emb_rowv_bf16g_cpu_ref(
        pm,
        g_sub,
        np.zeros(1, np.float32),
        np.zeros((1, 128), np.int8),
        np.zeros((1, 1), np.float32),
        step=1,
        cfg=cfg,
    )
    assert np.all(oa[2] != 0) and float(oa[3][0, 0]) >= 1e-35

    # Class C: warm m_scale > 0 with v_row == 0 and g == 0 -> MUST decay m, not exit cold.
    oc = step_emb_rowv_cpu_ref(
        np.full((1, 128), 0x3F80, dtype=np.uint16),
        np.zeros((1, 128), np.float32),
        np.zeros(1, np.float32),
        np.full((1, 128), 127, dtype=np.int8),
        np.full((1, 1), 1e-4, dtype=np.float32),
        step=2,
        cfg=cfg,
    )
    assert float(oc[3][0, 0]) < 1e-4 and float(oc[3][0, 0]) > 0.0

    # NaN / Inf rows stay safely quarantined (scale is NaN, INT8 code is 0 on NaN).
    g_bad = np.zeros((2, 128), dtype=np.float32)
    g_bad[0, 5] = np.float32(np.nan)
    g_bad[1, 5] = np.float32(np.inf)
    ob = step_emb_rowv_cpu_ref(
        np.full((2, 128), 0x3F80, dtype=np.uint16),
        g_bad,
        np.zeros(2, np.float32),
        np.zeros((2, 128), np.int8),
        np.zeros((2, 1), np.float32),
        step=1,
        cfg=cfg,
    )
    assert np.isnan(ob[3][0, 0]) and np.all(ob[2][0] == 0)
    assert np.isinf(ob[1][1])


def test_emb_rowv_mlx_optimizer_routing_tied_dedup_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ZipSRAdamWMLX routes emb_rowv via C++ ext (donated=1) and fallback (donated=0)."""
    tracker = _install_emb_fake_mlx(monkeypatch)
    shared = _EmbFakeArray(np.ones((64, 150), dtype=np.float32), "bfloat16")
    params = {
        "embed_tokens": shared,
        "lm_head": shared,
        "fp32_emb": _EmbFakeArray(np.ones((64, 150), dtype=np.float32), "float32"),
    }
    grads = {
        "embed_tokens": _EmbFakeArray(np.ones((64, 150), dtype=np.float32), "bfloat16"),
        "lm_head": _EmbFakeArray(np.ones((64, 150), dtype=np.float32), "bfloat16"),
        "fp32_emb": _EmbFakeArray(np.ones((64, 150), dtype=np.float32), "float32"),
    }

    # 1. Pure-Python Metal fallback (in_place_donated=0u).
    opt_fb = ZipSRAdamWMLX(learning_rate=1e-3, emb_state_mode="row_v_int8_m", emb_rowv_min_vocab=32)
    opt_fb.init(params)
    updated = opt_fb.apply_gradients(grads, params)
    assert tracker["eval_calls"] == 0
    assert updated["embed_tokens"] is updated["lm_head"]
    assert set(opt_fb.state["embed_tokens"].keys()) == {"v_row", "m_q_i8", "m_scale_i8"}
    assert opt_fb.state["lm_head"] == {}
    assert set(opt_fb.state["fp32_emb"].keys()) == {"w32", "m32", "v32"}
    assert list(opt_fb.emb_rowv_state.keys()) == ["embed_tokens"]
    launch = tracker["kernel_launches"][0]
    assert launch["name"] == "zipsr_emb_rowv_dense_v1_f32g"
    assert launch["grid"] == (64 * 64, 1, 1)
    assert launch["threadgroup"] == (64, 1, 1)
    assert int(launch["inputs"][5].arr[7]) == 0

    # 2. C++ extension path (zero reshape, in_place_donated=1u flag passed to Primitive).
    fake_ext = types.ModuleType("zipsr_mlx_ext")
    fake_ext.zipsr_inplace_step = lambda *a, **k: [a[0], a[2], a[3], a[4], a[5]]  # type: ignore[attr-defined]

    def _fake_emb(*args: Any, **kwargs: Any) -> list[Any]:
        tracker["cpp_emb_calls"].append({"n_args": len(args), "dims": args[5].arr.copy(), **kwargs})
        return [args[0], args[2], args[3], args[4]]

    fake_ext.zipsr_emb_rowv_dense_step = _fake_emb  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "zipsr_mlx_ext", fake_ext)

    opt_cpp = ZipSRAdamWMLX(
        learning_rate=1e-3, emb_state_mode="row_v_int8_m", emb_rowv_min_vocab=32
    )
    opt_cpp.init(params)
    opt_cpp.apply_gradients(grads, params)
    assert len(tracker["cpp_emb_calls"]) == 1
    assert tracker["cpp_emb_calls"][0]["n_args"] == 8
    assert int(tracker["cpp_emb_calls"][0]["dims"][7]) == 1
    assert tracker["eval_calls"] == 0

    # Direct metal_dispatch helper validation.
    cfg = ZipSRConfig(emb_state_mode="row_v_int8_m", emb_rowv_min_vocab=32)
    sc = compute_step_scalars(cfg, step=1)
    out = md.launch_emb_rowv_dense(
        _EmbFakeArray(np.zeros((4, 150), np.uint16), "uint16"),
        _EmbFakeArray(np.zeros((4, 150), np.uint16), "bfloat16"),
        (
            _EmbFakeArray(np.zeros((4,), np.float32), "float32"),
            _EmbFakeArray(np.zeros((4, 150), np.int8), "int8"),
            _EmbFakeArray(np.zeros((4, 2), np.float32), "float32"),
        ),
        scalars=sc,
        seed=42,
        step=1,
        is_first=True,
        cfg=cfg,
    )
    assert (
        len(out) == 4 and tracker["kernel_launches"][-1]["name"] == "zipsr_emb_rowv_dense_v1_bf16g"
    )
    assert int(tracker["kernel_launches"][-1]["inputs"][5].arr[7]) == 0


def test_checkpoint_v1_backward_compat_v2_roundtrip_and_tamper_rejection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify v1 load, v2 emb_rowv + base_weights_sha256 roundtrip, 16KiB mmap, and 1-bit reject."""
    _install_emb_fake_mlx(monkeypatch)
    mx = sys.modules["mlx.core"]

    # 1. Legacy v1 checkpoint loads cleanly into default ZipSRAdamW (missing v2 fields default).
    opt_v1 = ZipSRAdamW(learning_rate=1e-3)
    opt_v1.step_num = 3
    opt_v1._last_lr = 1e-3
    opt_v1.fp32_state["norm.w"] = (
        _EmbFakeArray(np.ones(16, np.float32), "float32"),
        _EmbFakeArray(np.zeros(16, np.float32), "float32"),
        _EmbFakeArray(np.ones(16, np.float32), "float32"),
    )
    sd_v1 = ckpt_mod.export_state_dict(opt_v1, mx)
    assert sd_v1["meta"]["schema_version"] == 1
    assert sd_v1["meta"]["format"] == "zipsr_mlx_adamw_v1"
    sd_v1["meta"]["config"].pop("emb_state_mode", None)
    sd_v1["meta"]["config"].pop("emb_rowv_min_vocab", None)
    opt_v1_dst = ZipSRAdamW(learning_rate=1e-3)
    ckpt_mod.import_state_dict(opt_v1_dst, sd_v1, mx, strict_config=True)
    assert opt_v1_dst.step_num == 3 and opt_v1_dst.base_weights_sha256 is None

    # 2. ZipSRAdamWMLX Schema v2 export/import with emb_rowv + base_weights_sha256.
    opt_m = ZipSRAdamWMLX(learning_rate=2e-3, emb_state_mode="row_v_int8_m", emb_rowv_min_vocab=16)
    params = {"embed_tokens": _EmbFakeArray(np.ones((32, 150), np.float32), "bfloat16")}
    opt_m.init(params)
    opt_m.state["step"] = _EmbFakeArray(np.asarray(5), "uint64")
    opt_m.state["embed_tokens"]["v_row"] = _EmbFakeArray(np.full(32, 0.25, np.float32), "float32")
    opt_m.state["embed_tokens"]["m_q_i8"] = _EmbFakeArray(np.full((32, 150), -7, np.int8), "int8")
    opt_m.state["embed_tokens"]["m_scale_i8"] = _EmbFakeArray(
        np.full((32, 2), 0.1, np.float32), "float32"
    )

    sd_v2 = opt_m.state_dict(base_weights_sha256=FAKE_BASE_SHA)
    assert sd_v2["meta"]["schema_version"] == 2
    assert sd_v2["meta"]["format"] == "zipsr_mlx_adamw_v2"
    assert sd_v2["meta"]["emb_rowv_keys"] == ["embed_tokens"]
    assert sd_v2["meta"]["emb_rowv_block_c"] == 128
    assert sd_v2["meta"]["emb_rowv_sparse_mode"] == "dense"
    assert sd_v2["meta"]["base_weights_sha256"] == FAKE_BASE_SHA
    assert set(sd_v2["tensors"].keys()) == {
        "emb_rowv.embed_tokens.v_row",
        "emb_rowv.embed_tokens.m_q_i8",
        "emb_rowv.embed_tokens.m_scale_i8",
    }

    opt_r = ZipSRAdamWMLX(learning_rate=2e-3, emb_state_mode="row_v_int8_m", emb_rowv_min_vocab=16)
    opt_r.load_state_dict(sd_v2, strict_config=True)
    assert int(opt_r.state["step"].item()) == 5
    assert opt_r.base_weights_sha256 == FAKE_BASE_SHA
    assert np.array_equal(
        opt_r.state["embed_tokens"]["m_q_i8"].arr, np.full((32, 150), -7, np.int8)
    )

    # Fail-closed validation checks.
    bad_sha = {"meta": {**sd_v2["meta"], "base_weights_sha256": "xyz"}, "tensors": sd_v2["tensors"]}
    with pytest.raises(ValueError, match="base_weights_sha256"):
        opt_r.load_state_dict(bad_sha)
    bad_blk = {"meta": {**sd_v2["meta"], "emb_rowv_block_c": 64}, "tensors": sd_v2["tensors"]}
    with pytest.raises(ValueError, match="emb_rowv_block_c"):
        opt_r.load_state_dict(bad_blk)
    bad_dt = {
        "meta": {
            **sd_v2["meta"],
            "dtypes": {**sd_v2["meta"]["dtypes"], "emb_rowv.embed_tokens.m_q_i8": "uint8"},
        },
        "tensors": sd_v2["tensors"],
    }
    with pytest.raises(ValueError, match="Dtype mismatch"):
        opt_r.load_state_dict(bad_dt)

    # 3. 16384 B aligned safetensors mmap roundtrip with I8/F32/BF16 + 1-bit tamper rejection.
    shard = tmp_path / "emb_v2.safetensors"
    np_tensors = {k: v.arr for k, v in sd_v2["tensors"].items()}
    info = cio.save_aligned_safetensors(
        shard, np_tensors, metadata={"schema_version": "2", "base_weights_sha256": FAKE_BASE_SHA}
    )
    assert info["file_size"] % 16384 == 0
    with cio.load_aligned_safetensors_mmap(shard, verify_sha256=True) as ckpt:
        assert ckpt.tensor_dtypes["emb_rowv.embed_tokens.m_q_i8"] == "I8"
        assert np.array_equal(
            ckpt.tensors["emb_rowv.embed_tokens.m_q_i8"], np_tensors["emb_rowv.embed_tokens.m_q_i8"]
        )
    corrupt = bytearray(shard.read_bytes())
    corrupt[info["data_start"]] ^= 0x01
    shard.write_bytes(bytes(corrupt))
    with pytest.raises(ValueError, match="weights_sha256 mismatch"):
        cio.load_aligned_safetensors_mmap(shard, verify_sha256=True)
