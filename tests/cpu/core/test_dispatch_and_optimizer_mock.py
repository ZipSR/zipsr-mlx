# Copyright 2026 A2O Labs (Apache-2.0).
"""Mocked CPU tests for MLX 0.33 compile_options dispatch and ZipSRAdamW semantics."""

from __future__ import annotations

import sys
import types
from typing import Any

import numpy as np
import pytest

from zipsr_mlx.cli.bench import _SCALE_PRESETS, _parse_scales
from zipsr_mlx.kernels import metal_dispatch as md
from zipsr_mlx.optim.adamw import ZipSRAdamW, _fnv1a_64, _group_tied_params


class _FakeArray:
    def __init__(self, arr: np.ndarray, dtype: str = "float32") -> None:
        self.arr = np.asarray(arr)
        self.dtype = dtype
        self.shape = self.arr.shape
        self.size = self.arr.size
        self.ndim = self.arr.ndim

    def reshape(self, shape: tuple[int, ...]) -> _FakeArray:
        return _FakeArray(self.arr.reshape(shape), self.dtype)

    def astype(self, dtype: str) -> _FakeArray:
        if dtype == "float32":
            return _FakeArray(self.arr.astype(np.float32), "float32")
        return _FakeArray(self.arr, dtype)

    def view(self, dtype: str) -> _FakeArray:
        return _FakeArray(self.arr, dtype)

    def __add__(self, other: Any) -> _FakeArray:
        val = other.arr if isinstance(other, _FakeArray) else other
        return _FakeArray(self.arr + val, self.dtype)

    def __radd__(self, other: Any) -> _FakeArray:
        val = other.arr if isinstance(other, _FakeArray) else other
        return _FakeArray(val + self.arr, self.dtype)

    def __sub__(self, other: Any) -> _FakeArray:
        val = other.arr if isinstance(other, _FakeArray) else other
        return _FakeArray(self.arr - val, self.dtype)

    def __rsub__(self, other: Any) -> _FakeArray:
        val = other.arr if isinstance(other, _FakeArray) else other
        return _FakeArray(val - self.arr, self.dtype)

    def __mul__(self, other: Any) -> _FakeArray:
        val = other.arr if isinstance(other, _FakeArray) else other
        return _FakeArray(self.arr * val, self.dtype)

    def __rmul__(self, other: Any) -> _FakeArray:
        val = other.arr if isinstance(other, _FakeArray) else other
        return _FakeArray(val * self.arr, self.dtype)

    def __truediv__(self, other: Any) -> _FakeArray:
        val = other.arr if isinstance(other, _FakeArray) else other
        return _FakeArray(self.arr / val, self.dtype)


def _install_fake_mlx(monkeypatch: pytest.MonkeyPatch) -> None:
    mx = types.SimpleNamespace(
        bfloat16="bfloat16",
        float32="float32",
        uint16="uint16",
        uint8="uint8",
        uint32="uint32",
        array=lambda val, dtype="float32": _FakeArray(np.asarray(val), dtype),
        zeros=lambda shape, dtype="float32": _FakeArray(np.zeros(shape, dtype=np.float32), dtype),
        zeros_like=lambda a: _FakeArray(np.zeros_like(a.arr), a.dtype),
        sqrt=lambda a: _FakeArray(np.sqrt(np.maximum(a.arr, 0.0)), a.dtype),
        eval=lambda *args: None,
    )

    def _flatten(tree: Any, prefix: str = "") -> list[tuple[str, Any]]:
        out: list[tuple[str, Any]] = []
        for k, v in tree.items():
            key = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                out.extend(_flatten(v, key))
            else:
                out.append((key, v))
        return out

    def _unflatten(items: list[tuple[str, Any]]) -> dict[str, Any]:
        return dict(items)

    utils = types.SimpleNamespace(tree_flatten=_flatten, tree_unflatten=_unflatten)
    root = types.ModuleType("mlx")
    root.core = mx  # type: ignore[attr-defined]
    root.utils = utils  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx", root)
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    monkeypatch.setitem(sys.modules, "mlx.utils", utils)


def test_compile_kernel_prefers_compile_options_on_mlx_033(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify MLX 0.33+ compile_options={'math_mode': 'safe'} is used before fallback."""
    calls: list[dict[str, Any]] = []

    def _fake_metal_kernel(
        name: str,
        input_names: list[str],
        output_names: list[str],
        header: str,
        source: str,
        ensure_row_contiguous: bool = True,
        compile_options: dict[str, Any] | None = None,
    ) -> str:
        calls.append({"name": name, "compile_options": compile_options})
        assert compile_options == {"math_mode": "safe"}
        return "compiled"

    fake_mx = types.SimpleNamespace(
        __version__="0.33.0",
        fast=types.SimpleNamespace(metal_kernel=_fake_metal_kernel),
    )
    md._KERNEL_CACHE.pop("_test_k_033", None)
    monkeypatch.setattr(md, "_import_mlx", lambda: fake_mx)
    res = md._compile_cached("_test_k_033", ["a"], ["b"], "return;")
    assert res == "compiled"
    assert calls[0]["compile_options"] == {"math_mode": "safe"}
    md._KERNEL_CACHE.pop("_test_k_033", None)


def test_compile_kernel_falls_back_on_mlx_029(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify MLX 0.29 fallback retries without compile_options when rejected."""
    calls: list[dict[str, Any]] = []

    def _fake_metal_kernel(**kwargs: Any) -> str:
        calls.append(kwargs)
        if "compile_options" in kwargs:
            raise TypeError("unexpected keyword argument 'compile_options'")
        return "compiled_029"

    _fake_metal_kernel.__doc__ = "metal_kernel(..., compile_options=...)"
    fake_mx = types.SimpleNamespace(
        __version__="0.29.3",
        fast=types.SimpleNamespace(metal_kernel=_fake_metal_kernel),
    )
    md._KERNEL_CACHE.pop("_test_k_029", None)
    monkeypatch.setattr(md, "_import_mlx", lambda: fake_mx)
    monkeypatch.setattr(md, "_supports_compile_options", lambda _mx: True)
    res = md._compile_cached("_test_k_029", ["a"], ["b"], "return;")
    assert res == "compiled_029"
    assert len(calls) == 2
    assert "compile_options" in calls[0] and "compile_options" not in calls[1]
    md._KERNEL_CACHE.pop("_test_k_029", None)


def test_optimizer_per_leaf_update_tied_weights_and_lr0(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify per-leaf model.update, tied weight dedup, 0-based LR, and FNV-1a seeds."""
    _install_fake_mlx(monkeypatch)
    seen_steps: list[int] = []
    seen_wd: list[float] = []

    def _fake_launch(p: Any, g: Any, state: Any, **kwargs: Any) -> tuple[Any, ...]:
        seen_wd.append(kwargs["scalars"].lr_wd_host)
        return (p, *state)

    monkeypatch.setattr("zipsr_mlx.optim.adamw.launch_adamw_block128", _fake_launch)

    shared_emb = _FakeArray(np.ones((2, 128), dtype=np.float32), "bfloat16")
    trunk = _FakeArray(np.ones((2, 128), dtype=np.float32), "bfloat16")
    norm_1d = _FakeArray(np.ones((128,), dtype=np.float32), "bfloat16")
    bias_2d = _FakeArray(np.ones((2, 128), dtype=np.float32), "bfloat16")

    class _FakeModel:
        def __init__(self) -> None:
            self.update_calls: list[dict[str, Any]] = []
            self.params = {
                "embed_tokens": shared_emb,
                "lm_head": shared_emb,
                "proj": trunk,
                "ln": norm_1d,
                "layer.bias": bias_2d,
            }

        def trainable_parameters(self) -> dict[str, Any]:
            return self.params

        def update(self, upd: dict[str, Any]) -> None:
            self.update_calls.append(upd)

    def _sched(step0: int) -> float:
        seen_steps.append(step0)
        return 1e-3 if step0 == 0 else 5e-4

    opt = ZipSRAdamW(learning_rate=_sched, weight_decay=0.05)
    model = _FakeModel()
    grads = {
        "embed_tokens": _FakeArray(np.ones((2, 128), dtype=np.float32)),
        "lm_head": _FakeArray(np.ones((2, 128), dtype=np.float32)),
        "proj": _FakeArray(np.ones((2, 128), dtype=np.float32)),
        "ln": _FakeArray(np.ones((128,), dtype=np.float32)),
        "layer.bias": _FakeArray(np.ones((2, 128), dtype=np.float32)),
    }
    lr0 = opt.step_model(model, grads)
    assert lr0 == 1e-3
    assert opt.learning_rate == 1e-3
    assert seen_steps == [0]
    assert len(model.update_calls) == 4
    assert [set(u.keys()) for u in model.update_calls] == [
        {"proj"},
        {"layer.bias"},
        {"ln"},
        {"embed_tokens", "lm_head"},
    ]
    assert seen_wd[0] > 0.0
    assert seen_wd[1] == 0.0
    assert _fnv1a_64("proj") != _fnv1a_64("layer.bias")
    assert len(_group_tied_params([("a", shared_emb), ("b", shared_emb)])) == 1


def test_step_model_island_ordering_hoisted_fparams_and_static_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify trunk-first island-ascending order, 2 fparams/step, and static cache reuse."""
    _install_fake_mlx(monkeypatch)
    fp_calls: list[Any] = []
    seen_dims: list[Any] = []
    seen_fp_ids: list[int] = []
    orig_build_fp = md.build_adamw_fparams

    def _spy_build_fp(scalars: Any, cfg: Any, mx: Any) -> Any:
        out = orig_build_fp(scalars, cfg, mx)
        fp_calls.append(out)
        return out

    def _spy_launch(p: Any, g: Any, state: Any, **kwargs: Any) -> tuple[Any, ...]:
        seen_fp_ids.append(id(kwargs["fparams"]))
        seen_dims.append(kwargs["static_cache"][0])
        return (p, *state)

    monkeypatch.setattr("zipsr_mlx.optim.adamw.build_adamw_fparams", _spy_build_fp)
    monkeypatch.setattr("zipsr_mlx.optim.adamw.launch_adamw_block128", _spy_launch)

    class _OrderModel:
        def __init__(self) -> None:
            self.update_calls: list[dict[str, Any]] = []
            self.params = {
                "embed_tokens": _FakeArray(np.ones((4, 128), dtype=np.float32), "bfloat16"),
                "ln": _FakeArray(np.ones((128,), dtype=np.float32), "bfloat16"),
                "proj": _FakeArray(np.ones((2, 128), dtype=np.float32), "bfloat16"),
                "layer.bias": _FakeArray(np.ones((2, 128), dtype=np.float32), "bfloat16"),
            }

        def trainable_parameters(self) -> dict[str, Any]:
            return self.params

        def update(self, upd: dict[str, Any]) -> None:
            self.update_calls.append(upd)

    model = _OrderModel()
    grads = {k: _FakeArray(np.ones(v.shape, dtype=np.float32)) for k, v in model.params.items()}
    opt = ZipSRAdamW(learning_rate=1e-3, weight_decay=0.05)
    opt.step_model(model, grads)
    assert len(fp_calls) == 2
    assert [next(iter(u.keys())) for u in model.update_calls] == [
        "proj",
        "layer.bias",
        "ln",
        "embed_tokens",
    ]
    assert seen_fp_ids[0] != seen_fp_ids[1]
    opt.step_model(model, grads)
    assert len(fp_calls) == 4
    assert seen_dims[0] is seen_dims[2]
    assert seen_dims[1] is seen_dims[3]


def test_launch_adamw_dispatches_64t_grid_and_threadgroup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify launch_adamw_block128 uses grid=(numel//2, 1, 1) and threadgroup=(64, 1, 1)."""
    recorded: dict[str, Any] = {}

    def _fake_kernel(**kwargs: Any) -> tuple[Any, ...]:
        recorded.update(kwargs)
        ins = kwargs["inputs"]
        return (ins[0], ins[2], ins[3], ins[4], ins[5])

    mx = types.SimpleNamespace(
        bfloat16="bfloat16",
        float32="float32",
        uint16="uint16",
        uint8="uint8",
        uint32="uint32",
        array=lambda val, dtype="float32": _FakeArray(np.asarray(val), dtype),
    )
    monkeypatch.setattr(md, "_import_mlx", lambda: mx)
    monkeypatch.setattr(md, "get_adamw_kernel", lambda **_kw: _fake_kernel)
    from zipsr_mlx.core.policy import ZipSRConfig, compute_step_scalars

    cfg = ZipSRConfig(learning_rate=1e-3, weight_decay=0.0)
    sc = compute_step_scalars(cfg, step=1)
    q_st = (
        _FakeArray(np.zeros((128,), dtype=np.uint8), "uint8"),
        _FakeArray(np.ones((2,), dtype=np.float32), "float32"),
        _FakeArray(np.zeros((128,), dtype=np.uint8), "uint8"),
        _FakeArray(np.ones((2,), dtype=np.float32), "float32"),
    )
    md.launch_adamw_block128(
        _FakeArray(np.zeros((256,), dtype=np.uint16), "uint16"),
        _FakeArray(np.zeros((256,), dtype=np.float32), "float32"),
        q_st,
        numel=256,
        scalars=sc,
        seed=7,
        step=1,
        is_first=True,
        cfg=cfg,
    )
    assert recorded["grid"] == (128, 1, 1)
    assert recorded["threadgroup"] == (64, 1, 1)


def test_bench_scales_and_specs() -> None:
    """Verify CLI scale parser rejects unknown scales and specs hit realistic sizes."""
    assert _parse_scales("124m, 500m, 1.5b") == ["124m", "500m", "1.5b"]
    with pytest.raises(SystemExit, match="Invalid scale"):
        _parse_scales("124m,999b")
    for key in ("124m", "500m", "1.5b", "7b", "14b", "32b"):
        layers, dim, ffn = _SCALE_PRESETS[key]
        assert layers > 0 and dim % 128 == 0 and ffn % 128 == 0


def test_metal_kernels_available_returns_false_without_mlx(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify metal_kernels_available() does not raise ModuleNotFoundError when mlx is absent."""
    monkeypatch.setattr(md.importlib.util, "find_spec", lambda name: None)
    assert md.metal_kernels_available() is False
