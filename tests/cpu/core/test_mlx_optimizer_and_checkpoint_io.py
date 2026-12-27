# Copyright 2026 A2O Labs (Apache-2.0).
"""CPU unit tests for ZipSRAdamWMLX (D-8) and 256B/16KiB aligned checkpoint_io (AUG-2 P2-2)."""

from __future__ import annotations

import json
import struct
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from zipsr_mlx.kernels import metal_dispatch as md
from zipsr_mlx.optim import checkpoint_io as cio
from zipsr_mlx.optim.mlx_optimizer import ZipSRAdamWMLX


class _GraphFakeArray:
    def __init__(self, arr: Any, dtype: str = "float32") -> None:
        self.arr = np.asarray(arr)
        self.dtype = dtype
        self.shape = self.arr.shape
        self.size = int(self.arr.size)
        self.ndim = self.arr.ndim

    def reshape(self, shape: tuple[int, ...]) -> _GraphFakeArray:
        return _GraphFakeArray(self.arr.reshape(shape), self.dtype)

    def astype(self, dtype: str) -> _GraphFakeArray:
        dt_map = {"float32": np.float32, "uint32": np.uint32, "uint64": np.uint64}
        if dtype in dt_map:
            return _GraphFakeArray(self.arr.astype(dt_map[dtype]), dtype)
        return _GraphFakeArray(self.arr.copy(), dtype)

    def view(self, dtype: str) -> _GraphFakeArray:
        return _GraphFakeArray(self.arr, dtype)

    def _raw(self, other: Any) -> Any:
        return other.arr if isinstance(other, _GraphFakeArray) else other

    def __add__(self, other: Any) -> _GraphFakeArray:
        return _GraphFakeArray(self.arr + self._raw(other), self.dtype)

    def __radd__(self, other: Any) -> _GraphFakeArray:
        return _GraphFakeArray(self._raw(other) + self.arr, self.dtype)

    def __sub__(self, other: Any) -> _GraphFakeArray:
        return _GraphFakeArray(self.arr - self._raw(other), self.dtype)

    def __rsub__(self, other: Any) -> _GraphFakeArray:
        return _GraphFakeArray(self._raw(other) - self.arr, self.dtype)

    def __mul__(self, other: Any) -> _GraphFakeArray:
        return _GraphFakeArray(self.arr * self._raw(other), self.dtype)

    def __rmul__(self, other: Any) -> _GraphFakeArray:
        return _GraphFakeArray(self._raw(other) * self.arr, self.dtype)

    def __truediv__(self, other: Any) -> _GraphFakeArray:
        return _GraphFakeArray(self.arr / self._raw(other), self.dtype)

    def __floordiv__(self, other: Any) -> _GraphFakeArray:
        return _GraphFakeArray(self.arr // self._raw(other), self.dtype)

    def __eq__(self, other: Any) -> Any:
        return _GraphFakeArray(self.arr == self._raw(other), "bool")

    def __gt__(self, other: Any) -> Any:
        return _GraphFakeArray(self.arr > self._raw(other), "bool")


def _install_graph_fake_mlx(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    tracker: dict[str, Any] = {"eval_calls": 0, "kernel_launches": [], "cpp_calls": []}

    def _eval(*_args: Any) -> None:
        tracker["eval_calls"] += 1

    def _metal_kernel(**kwargs: Any) -> Any:
        kname = kwargs["name"]

        def _launcher(**lkwargs: Any) -> tuple[Any, ...]:
            tracker["kernel_launches"].append({"name": kname, **lkwargs})
            ins = lkwargs["inputs"]
            return (ins[0], ins[2], ins[3], ins[4], ins[5])

        return _launcher

    def _stack(items: list[_GraphFakeArray]) -> _GraphFakeArray:
        return _GraphFakeArray(np.stack([x.arr for x in items]), items[0].dtype)

    mx = types.SimpleNamespace(
        bfloat16="bfloat16",
        float32="float32",
        uint16="uint16",
        uint8="uint8",
        uint32="uint32",
        uint64="uint64",
        array=lambda val, dtype="float32": _GraphFakeArray(np.asarray(val), dtype),
        zeros=lambda shape, dtype="float32": _GraphFakeArray(
            np.zeros(shape, dtype=np.float32), dtype
        ),
        zeros_like=lambda a: _GraphFakeArray(np.zeros_like(a.arr), a.dtype),
        sqrt=lambda a: _GraphFakeArray(np.sqrt(np.maximum(a.arr, 0.0)), a.dtype),
        power=lambda a, b: _GraphFakeArray(np.power(a.arr, b.arr), a.dtype),
        maximum=lambda a, b: _GraphFakeArray(np.maximum(a.arr, b.arr), a.dtype),
        stack=_stack,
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


def test_zipsr_adamw_mlx_zero_eval_fallback_and_cpp_ext_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ZipSRAdamWMLX performs zero internal mx.eval(), falls back cleanly, and uses C++ ext."""
    tracker = _install_graph_fake_mlx(monkeypatch)

    params = {
        "layers": [
            {"proj": _GraphFakeArray(np.ones((2, 128), dtype=np.float32), "bfloat16")},
            {"ln": _GraphFakeArray(np.ones((128,), dtype=np.float32), "bfloat16")},
        ],
        "embed_tokens": _GraphFakeArray(np.ones((4, 128), dtype=np.float32), "bfloat16"),
    }
    grads = {
        "layers": [
            {"proj": _GraphFakeArray(np.full((2, 128), 0.1, dtype=np.float32), "bfloat16")},
            {"ln": _GraphFakeArray(np.full((128,), 0.1, dtype=np.float32), "bfloat16")},
        ],
        "embed_tokens": _GraphFakeArray(np.full((4, 128), 0.1, dtype=np.float32), "bfloat16"),
    }

    # 1. Fallback path (zipsr_mlx_ext absent): zero mx.eval(), 64t Metal kernel invoked.
    opt_fb = ZipSRAdamWMLX(learning_rate=1e-3, weight_decay=0.01)
    assert opt_fb.using_cpp_extension is False
    opt_fb.init(params)
    updated = opt_fb.apply_gradients(grads, params)
    assert tracker["eval_calls"] == 0
    assert len(tracker["kernel_launches"]) == 1
    assert tracker["kernel_launches"][0]["threadgroup"] == (64, 1, 1)
    assert set(opt_fb.state["layers"][0]["proj"].keys()) == {"mq", "ms", "vq", "vs"}
    assert set(opt_fb.state["embed_tokens"].keys()) == {"w32", "m32", "v32"}
    assert updated["layers"][0]["proj"].shape == (2, 128)

    # 2. C++ extension path (mocked zipsr_mlx_ext): zero mx.eval(), 9-input packed ABI.
    fake_ext = types.ModuleType("zipsr_mlx_ext")

    def _fake_inplace(*args: Any, **kwargs: Any) -> list[Any]:
        tracker["cpp_calls"].append({"n_args": len(args), **kwargs})
        return [args[0], args[2], args[3], args[4], args[5]]

    fake_ext.zipsr_inplace_step = _fake_inplace  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "zipsr_mlx_ext", fake_ext)

    opt_cpp = ZipSRAdamWMLX(learning_rate=lambda s: s * 0.0 + 1e-3, weight_decay=0.01)
    assert opt_cpp.using_cpp_extension is True
    opt_cpp.init(params)
    opt_cpp.apply_gradients(grads, params)
    assert tracker["eval_calls"] == 0
    assert len(tracker["cpp_calls"]) == 1
    assert tracker["cpp_calls"][0]["n_args"] == 9
    assert tracker["cpp_calls"][0]["bf16_grad"] is True


def test_mlx_checkpoint_io_256b_tensor_and_16kib_shard_alignment(tmp_path: Path) -> None:
    """Verify header + every payload tensor are 256 B aligned, shard is 16384 B aligned, pad stripped."""
    tensors: dict[str, np.ndarray[Any, Any]] = {
        "a_small": np.arange(7, dtype=np.uint8),
        "b_scales": np.linspace(0.1, 1.0, 13, dtype=np.float32),
        "c_weights": np.arange(256, dtype=np.uint16).reshape(2, 128),
    }
    shard = tmp_path / "aligned.safetensors"
    info = cio.save_aligned_safetensors(shard, tensors, align_bytes=256, shard_pad_bytes=16384)
    assert info["file_size"] % 16384 == 0
    assert info["data_start"] % 256 == 0

    fenced = {"count": 0}

    def _fence() -> None:
        fenced["count"] += 1

    with cio.load_aligned_safetensors_mmap(shard, gpu_completion_fence=_fence) as ckpt:
        assert set(ckpt.tensors.keys()) == set(tensors.keys())
        assert all(not k.startswith("__zipsr_") for k in ckpt.tensors)
        for name, off in ckpt.tensor_offsets.items():
            assert off % 256 == 0, f"Tensor {name} offset {off} not 256B-aligned"
        for name, ref in tensors.items():
            assert np.array_equal(ckpt.tensors[name], ref)
    assert fenced["count"] == 1
    assert ckpt.closed is True


def test_mlx_checkpoint_io_weights_sha256_layout_invariance(tmp_path: Path) -> None:
    """Verify weights_sha256 is invariant across unpadded (0/0) vs aligned (256/16384) layouts."""
    rng = np.random.default_rng(2026)
    tensors = {
        "layer0.mq": rng.integers(0, 255, size=(64,), dtype=np.uint8),
        "layer0.ms": rng.standard_normal(5).astype(np.float32),
    }
    p_unpad = tmp_path / "unpadded.safetensors"
    p_align = tmp_path / "aligned.safetensors"
    i_unpad = cio.save_aligned_safetensors(p_unpad, tensors, align_bytes=0, shard_pad_bytes=0)
    i_align = cio.save_aligned_safetensors(p_align, tensors, align_bytes=256, shard_pad_bytes=16384)
    assert i_unpad["weights_sha256"] == i_align["weights_sha256"]
    assert i_unpad["weights_sha256"] == cio.compute_weights_sha256(tensors)
    assert i_align["file_size"] % 16384 == 0


def test_mlx_checkpoint_io_plant_fault_1bit_flip_must_fail(tmp_path: Path) -> None:
    """Plant a 1-bit flip in tensor payload and verify fail-closed weights_sha256 rejection."""
    tensors = {"w": np.arange(128, dtype=np.uint16)}
    shard = tmp_path / "corrupt.safetensors"
    info = cio.save_aligned_safetensors(shard, tensors, align_bytes=256, shard_pad_bytes=16384)
    raw = bytearray(shard.read_bytes())
    raw[info["data_start"]] ^= 0x01
    shard.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="weights_sha256 mismatch"):
        cio.load_aligned_safetensors_mmap(shard, verify_sha256=True)


def test_mlx_checkpoint_io_rejects_unaligned_file_size_before_mmap(tmp_path: Path) -> None:
    """Reject truncated/unaligned shard sizes and non-page mmap offsets before entering mmap."""
    bad_shard = tmp_path / "truncated.safetensors"
    bad_shard.write_bytes(b"\x00" * 1024)
    with pytest.raises(ValueError, match="Unaligned mmap shard size"):
        cio.load_aligned_safetensors_mmap(bad_shard)
    with pytest.raises(ValueError, match="Invalid mmap offset"):
        cio.validate_mmap_shard_alignment(16384, page_align=16384, mmap_offset=256)


def test_zipsr_adamw_mlx_lazy_init_uses_parameters_and_skips_none_grads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FIX-2A-1: lazy apply_gradients initializes from parameters, keeps BF16 trunk, skips None."""
    tracker = _install_graph_fake_mlx(monkeypatch)
    params: dict[str, Any] = {
        "norm": {"weight": _GraphFakeArray(np.ones((64,), dtype=np.float32), "float32")},
        "proj": _GraphFakeArray(np.full((2, 128), 5.0, dtype=np.float32), "bfloat16"),
        "frozen": _GraphFakeArray(np.full((64,), 3.0, dtype=np.float32), "float32"),
        "optional_none": None,
    }
    grads: dict[str, Any] = {
        "norm": {"weight": _GraphFakeArray(np.zeros((64,), dtype=np.float32), "float32")},
        "proj": _GraphFakeArray(np.zeros((2, 128), dtype=np.float32), "float32"),
        "frozen": None,
        "optional_none": None,
    }
    opt = ZipSRAdamWMLX(learning_rate=1e-3, betas=(0.9, 0.999), weight_decay=0.0)
    updated = opt.apply_gradients(grads, params)

    assert tracker["eval_calls"] == 0
    assert np.allclose(updated["norm"]["weight"].arr, 1.0)
    assert np.allclose(opt.state["norm"]["weight"]["w32"].arr, 1.0)
    assert set(opt.state["proj"].keys()) == {"mq", "ms", "vq", "vs"}
    assert len(tracker["kernel_launches"]) == 1
    assert tracker["kernel_launches"][0]["name"] == "zipsr_adamw_nf4_dyn4_v5_f32g"
    assert np.allclose(updated["proj"].arr, 5.0)
    assert "frozen" not in updated
    assert "optional_none" not in updated


def test_zipsr_adamw_mlx_checkpoint_resume_preserves_momentum_and_apply_single(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FIX-2A-2: opt2.state resume preserves momentum; apply_single isolates leaves & step>=1."""
    tracker = _install_graph_fake_mlx(monkeypatch)
    params = {
        "norm": _GraphFakeArray(np.ones((64,), dtype=np.float32), "float32"),
        "proj": _GraphFakeArray(np.full((2, 128), 5.0, dtype=np.float32), "bfloat16"),
    }
    zero_grads = {
        "norm": _GraphFakeArray(np.zeros((64,), dtype=np.float32), "float32"),
        "proj": _GraphFakeArray(np.zeros((2, 128), dtype=np.float32), "bfloat16"),
    }
    opt1 = ZipSRAdamWMLX(learning_rate=1e-3, betas=(0.9, 0.999), weight_decay=0.0)
    opt1.init(params)
    opt1.state["norm"]["m32"] = _GraphFakeArray(np.full((64,), 0.5, dtype=np.float32), "float32")
    opt1.state["proj"]["ms"] = _GraphFakeArray(np.full((2,), 0.25, dtype=np.float32), "float32")
    opt1.state["step"] = _GraphFakeArray(np.asarray(10), "uint64")

    opt2 = ZipSRAdamWMLX(learning_rate=1e-3, betas=(0.9, 0.999), weight_decay=0.0)
    opt2.state = opt1.state
    opt2.apply_gradients(zero_grads, params)
    assert np.allclose(opt2.state["norm"]["m32"].arr, 0.45)
    assert np.allclose(opt2.state["proj"]["ms"].arr, 0.25)

    # Fresh optimizer at step == 0: mixed island/trunk apply_single has no KeyError and clamps step.
    opt3 = ZipSRAdamWMLX(learning_rate=1e-3, betas=(0.9, 0.999), weight_decay=0.0)
    st_island: dict[str, Any] = {
        "w32": _GraphFakeArray(np.ones((64,), dtype=np.float32), "float32"),
        "m32": _GraphFakeArray(np.full((64,), 0.5, dtype=np.float32), "float32"),
        "v32": _GraphFakeArray(np.ones((64,), dtype=np.float32), "float32"),
    }
    st_trunk: dict[str, Any] = {}
    out_island = opt3.apply_single(zero_grads["norm"], params["norm"], st_island)
    assert np.all(np.isfinite(out_island.arr))
    assert np.allclose(st_island["m32"].arr, 0.45)
    out_trunk = opt3.apply_single(zero_grads["proj"], params["proj"], st_trunk)
    assert out_trunk.shape == (2, 128)
    assert int(tracker["kernel_launches"][-1]["inputs"][8].arr[0]) == 1
    out_island2 = opt3.apply_single(zero_grads["norm"], params["norm"], st_island)
    assert np.allclose(st_island["m32"].arr, 0.405)
    assert np.all(np.isfinite(out_island2.arr))


def test_mlx_checkpoint_io_bf16_and_bool_aligned_roundtrip(tmp_path: Path) -> None:
    """FIX-2A-3: lossless BF16 (16-bit LE) and BOOL aligned safetensors save/mmap roundtrip."""
    bf16_bits = np.array([[0x3F80, 0x4000, 0xC000, 0x3FC0]], dtype=np.uint16)
    bool_mask = np.array([True, False, True, True, False], dtype=np.bool_)
    payload = {"w_bf16": bf16_bits, "gate_mask": bool_mask}
    dtypes = {"w_bf16": "BF16"}

    shard = tmp_path / "bf16_bool_aligned.safetensors"
    unpad = tmp_path / "bf16_bool_unpadded.safetensors"
    info_a = cio.save_aligned_safetensors(
        shard, payload, align_bytes=256, shard_pad_bytes=16384, tensor_dtypes=dtypes
    )
    info_u = cio.save_aligned_safetensors(
        unpad, payload, align_bytes=0, shard_pad_bytes=0, tensor_dtypes=dtypes
    )
    assert info_a["file_size"] % 16384 == 0
    assert info_a["data_start"] % 256 == 0
    assert info_a["weights_sha256"] == info_u["weights_sha256"]

    raw_bytes = shard.read_bytes()
    (hdr_len,) = struct.unpack("<Q", raw_bytes[:8])
    header = json.loads(raw_bytes[8 : 8 + hdr_len].decode("utf-8"))
    assert header["w_bf16"]["dtype"] == "BF16"
    assert header["gate_mask"]["dtype"] == "BOOL"

    with cio.load_aligned_safetensors_mmap(shard, verify_sha256=True) as ckpt:
        assert ckpt.tensor_dtypes == {"gate_mask": "BOOL", "w_bf16": "BF16"}
        assert ckpt.tensors["w_bf16"].dtype == np.dtype("<u2")
        assert ckpt.tensors["gate_mask"].dtype == np.dtype("bool")
        assert np.array_equal(ckpt.tensors["w_bf16"], bf16_bits)
        assert np.array_equal(ckpt.tensors["gate_mask"], bool_mask)
        assert (
            cio.compute_weights_sha256(ckpt.tensors, tensor_dtypes=ckpt.tensor_dtypes)
            == info_a["weights_sha256"]
        )

    # Plant 1-bit flip inside BF16 payload -> fail-closed SHA-256 rejection.
    corrupt = bytearray(raw_bytes)
    corrupt[info_a["data_start"]] ^= 0x01
    shard.write_bytes(bytes(corrupt))
    with pytest.raises(ValueError, match="weights_sha256 mismatch"):
        cio.load_aligned_safetensors_mmap(shard, verify_sha256=True)


def test_zipsr_adamw_mlx_no_redundant_reshape_tied_dedup_and_fp32_cautious(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """WI-1: zero reshape on C++ ext path, tied param dedup, and optional hard-gated Cautious."""
    tracker = _install_graph_fake_mlx(monkeypatch)
    mx = sys.modules["mlx.core"]
    mx.mean = lambda a: _GraphFakeArray(np.asarray(np.mean(a.arr), dtype=np.float32), "float32")
    mx.where = lambda cond, a, b: _GraphFakeArray(
        np.where(cond.arr, a.arr, b.arr).astype(np.float32), "float32"
    )

    reshape_calls = {"count": 0}

    class _CountingArr(_GraphFakeArray):
        def reshape(self, shape: tuple[int, ...]) -> _GraphFakeArray:
            reshape_calls["count"] += 1
            return super().reshape(shape)

    fake_ext = types.ModuleType("zipsr_mlx_ext")

    def _fake_inplace(*args: Any, **kwargs: Any) -> list[Any]:
        tracker["cpp_calls"].append({"shape": args[0].shape, "n_args": len(args), **kwargs})
        return [args[0], args[2], args[3], args[4], args[5]]

    fake_ext.zipsr_inplace_step = _fake_inplace  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "zipsr_mlx_ext", fake_ext)

    shared_emb = _CountingArr(np.ones((4, 128), dtype=np.float32), "bfloat16")
    trunk = _CountingArr(np.ones((2, 128), dtype=np.float32), "bfloat16")
    params = {"embed_tokens": shared_emb, "lm_head": shared_emb, "proj": trunk}
    grads = {
        "embed_tokens": _CountingArr(np.full((4, 128), 1.0, dtype=np.float32), "bfloat16"),
        "lm_head": _CountingArr(np.full((4, 128), 2.0, dtype=np.float32), "bfloat16"),
        "proj": _CountingArr(np.full((2, 128), 0.1, dtype=np.float32), "bfloat16"),
    }

    opt = ZipSRAdamWMLX(
        learning_rate=1e-3,
        weight_decay=0.0,
        cautious_max_scale=4.0,
        fp32_island_cautious=True,
    )
    opt.init(params)
    updated = opt.apply_gradients(grads, params)
    assert reshape_calls["count"] == 0
    assert tracker["cpp_calls"][0]["shape"] == (2, 128)
    assert updated["embed_tokens"] is updated["lm_head"]
    assert opt.state["lm_head"] == {}
    # Summed tied grad = 1.0 + 2.0 = 3.0; first step m = 0.1 * 3.0 = 0.3
    assert np.allclose(opt.state["embed_tokens"]["m32"].arr, 0.3)
    assert tracker["eval_calls"] == 0
