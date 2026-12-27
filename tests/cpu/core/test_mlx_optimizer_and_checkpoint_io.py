# Copyright 2026 A2O Labs (Apache-2.0).
"""CPU unit tests for ZipSRAdamWMLX (D-8) and 256B/16KiB aligned checkpoint_io (AUG-2 P2-2)."""

from __future__ import annotations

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
    tensors = {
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
