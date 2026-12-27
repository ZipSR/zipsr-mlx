# Copyright 2026 A2O Labs (Apache-2.0).
"""Mocked CPU tests for MLX 0.33 compile_options dispatch and ZipSRAdamW semantics."""

from __future__ import annotations

import json
import sys
import types
import weakref
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from zipsr_mlx.cli import bench as bench_mod
from zipsr_mlx.cli.bench import _SCALE_PRESETS, _parse_scales
from zipsr_mlx.kernels import metal_dispatch as md
from zipsr_mlx.optim.adamw import (
    ZipSRAdamW,
    _fnv1a_64,
    _get_compiled_fp32_step,
    _group_tied_params,
)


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
        if isinstance(tree, dict):
            for k, v in tree.items():
                key = f"{prefix}.{k}" if prefix else k
                if isinstance(v, (dict, list)):
                    out.extend(_flatten(v, key))
                else:
                    out.append((key, v))
        elif isinstance(tree, list):
            for idx, v in enumerate(tree):
                key = f"{prefix}.{idx}" if prefix else str(idx)
                if isinstance(v, (dict, list)):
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

    opt = ZipSRAdamW(learning_rate=_sched, weight_decay=0.05, eval_chunk_size=1)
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
    """Verify trunk-first island-ascending order, 2 fparams & 2 step_u/step, and static cache reuse."""
    _install_fake_mlx(monkeypatch)
    fp_calls: list[Any] = []
    step_u_calls: list[Any] = []
    seen_dims: list[Any] = []
    seen_fp_ids: list[int] = []
    seen_step_u_ids: list[int] = []
    orig_build_fp = md.build_adamw_fparams
    orig_build_su = md.build_adamw_step_u

    def _spy_build_fp(scalars: Any, cfg: Any, mx: Any) -> Any:
        out = orig_build_fp(scalars, cfg, mx)
        fp_calls.append(out)
        return out

    def _spy_build_su(step: int, is_first: bool, mx: Any) -> Any:
        out = orig_build_su(step, is_first, mx)
        step_u_calls.append(out)
        return out

    def _spy_launch(p: Any, g: Any, state: Any, **kwargs: Any) -> tuple[Any, ...]:
        seen_fp_ids.append(id(kwargs["fparams"]))
        seen_dims.append(kwargs["dims_seed_flags"])
        seen_step_u_ids.append(id(kwargs["step_u"]))
        return (p, *state)

    monkeypatch.setattr("zipsr_mlx.optim.adamw.build_adamw_fparams", _spy_build_fp)
    monkeypatch.setattr("zipsr_mlx.optim.adamw.build_adamw_step_u", _spy_build_su)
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
    opt = ZipSRAdamW(learning_rate=1e-3, weight_decay=0.05, eval_chunk_size=1)
    opt.step_model(model, grads)
    assert len(fp_calls) == 2
    assert len(step_u_calls) == 2
    assert [next(iter(u.keys())) for u in model.update_calls] == [
        "proj",
        "layer.bias",
        "ln",
        "embed_tokens",
    ]
    assert seen_fp_ids[0] != seen_fp_ids[1]
    assert seen_step_u_ids[0] == seen_step_u_ids[1]
    assert seen_dims[0].shape == (6,)
    opt.step_model(model, grads)
    assert len(fp_calls) == 4
    assert len(step_u_calls) == 4
    assert seen_dims[0] is seen_dims[2]
    assert seen_dims[1] is seen_dims[3]
    assert seen_step_u_ids[2] == seen_step_u_ids[3]
    assert seen_step_u_ids[0] != seen_step_u_ids[2]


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


def test_fp32_core_return_order_places_fp32_states_before_bf16_weight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify T1-0 return tuple order (w32, m32, v32, p_new) aligns FP32 itemsize for donation."""
    _install_fake_mlx(monkeypatch)
    mx = sys.modules["mlx.core"]
    fn = _get_compiled_fp32_step(mx, "bfloat16")
    w32 = _FakeArray(np.ones((4,), dtype=np.float32), "float32")
    m32 = _FakeArray(np.zeros((4,), dtype=np.float32), "float32")
    v32 = _FakeArray(np.zeros((4,), dtype=np.float32), "float32")
    g = _FakeArray(np.full((4,), 0.1, dtype=np.float32), "bfloat16")
    out = fn(w32, m32, v32, g, 0.9, 0.1, 0.999, 0.001, 10.0, 31.62, 1e-8, 1e-3, 1e-5)
    assert len(out) == 4
    assert [x.dtype for x in out] == ["float32", "float32", "float32", "bfloat16"]


def test_consume_grads_nested_dict_list_and_zero_ulp_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify consume_grads=True clears nested dict/list grads before islands and matches 0-ULP."""
    _install_fake_mlx(monkeypatch)
    mx = sys.modules["mlx.core"]
    trunk_refs: list[weakref.ref[Any]] = []
    trunk_dead_before_island_eval: list[bool] = []

    def _hook_eval(*args: Any) -> None:
        if trunk_refs and len(args) == 8:
            trunk_dead_before_island_eval.append(all(r() is None for r in trunk_refs))

    monkeypatch.setattr(mx, "eval", _hook_eval)

    def _det_launch(p: Any, g: Any, state: Any, **kwargs: Any) -> tuple[Any, ...]:
        upd = _FakeArray(p.arr - kwargs["scalars"].lr * g.arr, "uint16")
        return (upd, *state)

    monkeypatch.setattr("zipsr_mlx.optim.adamw.launch_adamw_block128", _det_launch)

    class _NestedModel:
        def __init__(self, tree: dict[str, Any]) -> None:
            self.tree = tree
            self.flat_updated: dict[str, np.ndarray] = {}

        def trainable_parameters(self) -> dict[str, Any]:
            return self.tree

        def update(self, upd: dict[str, Any]) -> None:
            for k, v in upd.items():
                self.flat_updated[k] = v.arr.copy()

    def _make_pair() -> tuple[_NestedModel, dict[str, Any]]:
        rng = np.random.default_rng(123)
        p_tree = {
            "model": {
                "layers": [
                    {
                        "q_proj": _FakeArray(
                            rng.standard_normal((2, 128)).astype(np.float32), "bfloat16"
                        ),
                        "k_proj": _FakeArray(
                            rng.standard_normal((2, 128)).astype(np.float32), "bfloat16"
                        ),
                    },
                    {"ln": _FakeArray(rng.standard_normal((128,)).astype(np.float32), "bfloat16")},
                ],
                "embed_tokens": _FakeArray(
                    rng.standard_normal((4, 128)).astype(np.float32), "bfloat16"
                ),
            },
            "list_trunk": [
                _FakeArray(rng.standard_normal((2, 128)).astype(np.float32), "bfloat16")
            ],
            "flat.dotted": _FakeArray(rng.standard_normal((2, 128)).astype(np.float32), "bfloat16"),
        }
        g_tree = {
            "model": {
                "layers": [
                    {
                        "q_proj": _FakeArray(
                            rng.standard_normal((2, 128)).astype(np.float32), "bfloat16"
                        ),
                        "k_proj": _FakeArray(
                            rng.standard_normal((2, 128)).astype(np.float32), "bfloat16"
                        ),
                    },
                    {"ln": _FakeArray(rng.standard_normal((128,)).astype(np.float32), "bfloat16")},
                ],
                "embed_tokens": _FakeArray(
                    rng.standard_normal((4, 128)).astype(np.float32), "bfloat16"
                ),
            },
            "list_trunk": [
                _FakeArray(rng.standard_normal((2, 128)).astype(np.float32), "bfloat16")
            ],
            "flat.dotted": _FakeArray(rng.standard_normal((2, 128)).astype(np.float32), "bfloat16"),
        }
        return _NestedModel(p_tree), g_tree

    m_keep, g_keep = _make_pair()
    m_drop, g_drop = _make_pair()
    opt_keep = ZipSRAdamW(learning_rate=1e-3, eval_chunk_size=1)
    opt_drop = ZipSRAdamW(learning_rate=1e-3, eval_chunk_size=8)
    opt_keep.step_model(m_keep, g_keep, consume_grads=False)
    trunk_refs.extend(
        [
            weakref.ref(g_drop["model"]["layers"][0]["q_proj"]),
            weakref.ref(g_drop["model"]["layers"][0]["k_proj"]),
            weakref.ref(g_drop["list_trunk"][0]),
            weakref.ref(g_drop["flat.dotted"]),
        ]
    )
    opt_drop.step_model(m_drop, g_drop, consume_grads=True)

    assert "q_proj" in g_keep["model"]["layers"][0]
    assert g_keep["list_trunk"][0] is not None
    assert "flat.dotted" in g_keep
    assert g_drop["model"]["layers"][0] == {}
    assert g_drop["model"]["layers"][1] == {}
    assert g_drop["list_trunk"] == [None]
    assert "embed_tokens" not in g_drop["model"]
    assert "flat.dotted" not in g_drop
    assert trunk_dead_before_island_eval == [True]
    assert set(m_keep.flat_updated) == set(m_drop.flat_updated)
    for k in m_keep.flat_updated:
        assert np.array_equal(m_keep.flat_updated[k], m_drop.flat_updated[k])


def test_chunked_eval_per_chunk_update_small_coalesce_and_giant_k1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify trunk K-chunking updates per chunk, small islands coalesce to 1, giant islands stay K=1."""
    _install_fake_mlx(monkeypatch)
    mx = sys.modules["mlx.core"]
    eval_counts: list[int] = []
    monkeypatch.setattr(mx, "eval", lambda *args: eval_counts.append(len(args)))
    monkeypatch.setattr(
        "zipsr_mlx.optim.adamw.launch_adamw_block128", lambda p, g, st, **_kw: (p, *st)
    )

    class _SizedFake(_FakeArray):
        def __init__(self, arr: np.ndarray, dtype: str, logical_size: int) -> None:
            super().__init__(arr, dtype)
            self.size = logical_size

    params: dict[str, Any] = {}
    grads: dict[str, Any] = {}
    for i in range(10):
        k = f"layers.{i}.proj.weight"
        params[k] = _FakeArray(np.ones((2, 128), dtype=np.float32), "bfloat16")
        grads[k] = _FakeArray(np.full((2, 128), 0.1, dtype=np.float32), "bfloat16")
    for i in range(5):
        k = f"layers.{i}.ln.weight"
        params[k] = _FakeArray(np.ones((128,), dtype=np.float32), "bfloat16")
        grads[k] = _FakeArray(np.full((128,), 0.1, dtype=np.float32), "bfloat16")
    params["embed_tokens.weight"] = _SizedFake(
        np.ones((4, 128), dtype=np.float32), "bfloat16", 2_000_000
    )
    grads["embed_tokens.weight"] = _SizedFake(
        np.full((4, 128), 0.1, dtype=np.float32), "bfloat16", 2_000_000
    )
    params["lm_head.weight"] = _SizedFake(
        np.ones((4, 128), dtype=np.float32), "bfloat16", 3_000_000
    )
    grads["lm_head.weight"] = _SizedFake(
        np.full((4, 128), 0.1, dtype=np.float32), "bfloat16", 3_000_000
    )

    class _TrackModel:
        def __init__(self) -> None:
            self.update_calls: list[list[str]] = []

        def trainable_parameters(self) -> dict[str, Any]:
            return params

        def update(self, upd: dict[str, Any]) -> None:
            self.update_calls.append(sorted(upd.keys()))

    model = _TrackModel()
    opt = ZipSRAdamW(learning_rate=1e-3, eval_chunk_size=8)
    opt.step_model(model, grads)
    # 10 trunk leaves -> [8, 2]; 5 small islands -> [5]; 2 giant islands -> [1], [1].
    assert [len(c) for c in model.update_calls] == [8, 2, 5, 1, 1]
    assert model.update_calls[-2] == ["embed_tokens.weight"]
    assert model.update_calls[-1] == ["lm_head.weight"]
    assert eval_counts == [40, 10, 20, 4, 4]
    for bad in (0, -2, True, False):
        with pytest.raises(ValueError, match="eval_chunk_size"):
            ZipSRAdamW(eval_chunk_size=bad)


def test_bench_cli_cache_limit_and_three_memory_metrics(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify --cache-limit-mb calls set_cache_limit and emits active_gib, peak_gib, cache_gib."""
    seen: dict[str, Any] = {"cache_limits": [], "resets": 0}
    mx = types.SimpleNamespace(
        bfloat16="bfloat16",
        float32="float32",
        uint16="uint16",
        uint8="uint8",
        uint32="uint32",
        __version__="0.29.3",
        set_cache_limit=lambda lim: seen["cache_limits"].append(lim),
        clear_cache=lambda: None,
        reset_peak_memory=lambda: seen.__setitem__("resets", seen["resets"] + 1),
        get_active_memory=lambda: int(1.5 * 1024**3),
        get_peak_memory=lambda: int(1.6 * 1024**3),
        get_cache_memory=lambda: int(0.25 * 1024**3),
        eval=lambda *args: None,
        random=types.SimpleNamespace(
            normal=lambda shape: _FakeArray(np.zeros(shape, dtype=np.float32), "float32")
        ),
    )

    class _FakeMod:
        def parameters(self) -> dict[str, Any]:
            return self.__dict__

    nn = types.SimpleNamespace(Module=_FakeMod)
    root = types.ModuleType("mlx")
    root.core = mx  # type: ignore[attr-defined]
    root.nn = nn  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx", root)
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    monkeypatch.setitem(sys.modules, "mlx.nn", nn)
    monkeypatch.setattr(bench_mod, "_preset_shapes", lambda _s: [("l0_q", (2, 128))])

    class _FakeOpt:
        def __init__(self, learning_rate: float = 1e-4) -> None:
            self.zipsr_params = 256

        def step_model(self, _model: Any, _grads: Any) -> float:
            return 1e-4

    monkeypatch.setattr("zipsr_mlx.optim.adamw.ZipSRAdamW", _FakeOpt)
    out_file = tmp_path / "bench.json"
    rc = bench_mod.main(["--scales", "124m", "--cache-limit-mb", "512", "--out", str(out_file)])
    assert rc == 0
    assert seen["cache_limits"] == [512 * 1024 * 1024]
    assert seen["resets"] == 1
    doc = json.loads(out_file.read_text(encoding="utf-8"))
    assert doc["cache_limit_mb"] == 512
    row = doc["scales"][0]
    assert row["active_gib"] == 1.5
    assert row["peak_gib"] == 1.6
    assert row["cache_gib"] == 0.25
    assert row["active_gb"] == 1.5
    assert row["peak_gb"] == 1.6
    with pytest.raises(SystemExit, match="--cache-limit-mb"):
        bench_mod.main(["--cache-limit-mb", "-1"])


def test_large_fp32_island_split_4x1_compile_early_release_and_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify M4-REG-1: large FP32 islands use 4x 1-output compiles with early del and parity."""
    from zipsr_mlx.core.policy import compute_step_scalars
    from zipsr_mlx.optim import adamw as adamw_mod

    _install_fake_mlx(monkeypatch)
    mx = sys.modules["mlx.core"]
    monkeypatch.setattr(adamw_mod, "_SMALL_ISLAND_MAX_NUMEL", 256)

    compiled: list[tuple[str, bool]] = []
    calls: list[tuple[str, bool, bool]] = []
    stage_hooks: dict[str, Any] = {}
    eval_sizes: list[int] = []
    eval_hooks: list[Any] = []

    def _spy_compile(fn: Any, *, shapeless: bool = False) -> Any:
        compiled.append((fn.__name__, bool(shapeless)))

        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            hook = stage_hooks.get(fn.__name__)
            if hook is not None:
                hook()
            res = fn(*args, **kwargs)
            calls.append((fn.__name__, isinstance(res, tuple), bool(shapeless)))
            return res

        return _wrapped

    def _spy_eval(*args: Any) -> None:
        eval_sizes.append(len(args))
        for hook in eval_hooks:
            hook(args)

    monkeypatch.setattr(mx, "compile", _spy_compile, raising=False)
    monkeypatch.setattr(mx, "eval", _spy_eval)

    def _run_large_parity(out_dtype: str) -> None:
        rng = np.random.default_rng(7 if out_dtype == "bfloat16" else 11)
        p0_np = rng.standard_normal((4, 128)).astype(np.float32)
        g1_np = rng.standard_normal((4, 128)).astype(np.float32) * np.float32(0.1)
        g2_np = rng.standard_normal((4, 128)).astype(np.float32) * np.float32(0.1)

        compiled.clear()
        calls.clear()
        eval_sizes.clear()
        stage_hooks.clear()
        eval_hooks.clear()

        class _SingleModel:
            def __init__(self, p_arr: _FakeArray) -> None:
                self.params: dict[str, Any] = {"embed_tokens": p_arr}

            def trainable_parameters(self) -> dict[str, Any]:
                return self.params

            def update(self, upd: dict[str, Any]) -> None:
                self.params.update(upd)

        model = _SingleModel(_FakeArray(p0_np.copy(), out_dtype))
        opt = ZipSRAdamW(learning_rate=1e-3, weight_decay=0.05, eval_chunk_size=8)
        g1 = {"embed_tokens": _FakeArray(g1_np.copy(), out_dtype)}
        opt.step_model(model, g1, consume_grads=True)
        assert g1 == {}
        assert compiled == [
            ("_c_m", False),
            ("_c_v", False),
            ("_c_w", False),
            ("_c_p", False),
        ]
        assert calls == [
            ("_c_m", False, False),
            ("_c_v", False, False),
            ("_c_w", False, False),
            ("_c_p", False, False),
        ]
        assert eval_sizes == [4]

        # Compare step 1 against reference 4-output compiled kernel.
        ref_fn = _get_compiled_fp32_step(mx, out_dtype, shapeless=False)
        sc1 = compute_step_scalars(opt.config, step=1, lr_override=1e-3)
        st_t1, _ = adamw_mod._make_fp32_scalar_tuples(sc1, mx)
        rw0 = _FakeArray(p0_np.copy(), "float32")
        rm0 = _FakeArray(np.zeros_like(p0_np), "float32")
        rv0 = _FakeArray(np.zeros_like(p0_np), "float32")
        rw1, rm1, rv1, rp1 = ref_fn(rw0, rm0, rv0, _FakeArray(g1_np.copy(), out_dtype), *st_t1)
        w1, m1, v1 = opt.fp32_state["embed_tokens"]
        assert np.array_equal(w1.arr, rw1.arr)
        assert np.array_equal(m1.arr, rm1.arr)
        assert np.array_equal(v1.arr, rv1.arr)
        assert np.array_equal(model.params["embed_tokens"].arr, rp1.arr)

        # Verify eager release of old state and grad refs during step 2.
        ref_w = weakref.ref(w1)
        ref_m = weakref.ref(m1)
        ref_v = weakref.ref(v1)
        del w1, m1, v1
        g2_arr = _FakeArray(g2_np.copy(), out_dtype)
        ref_g2 = weakref.ref(g2_arr)
        g2 = {"embed_tokens": g2_arr}
        del g2_arr

        checks: dict[str, bool] = {}
        stage_hooks["_c_v"] = lambda: checks.__setitem__("m_dead_in_cv", ref_m() is None)
        stage_hooks["_c_p"] = lambda: checks.__setitem__(
            "wv_dead_in_cp", ref_w() is None and ref_v() is None
        )
        eval_hooks.append(
            lambda args: checks.__setitem__(
                "all_dead_at_eval",
                len(args) == 4
                and ref_m() is None
                and ref_v() is None
                and ref_w() is None
                and ref_g2() is None,
            )
        )
        calls.clear()
        eval_sizes.clear()
        opt.step_model(model, g2, consume_grads=True)
        assert g2 == {}
        assert calls == [
            ("_c_m", False, False),
            ("_c_v", False, False),
            ("_c_w", False, False),
            ("_c_p", False, False),
        ]
        assert eval_sizes == [4]
        assert checks == {
            "m_dead_in_cv": True,
            "wv_dead_in_cp": True,
            "all_dead_at_eval": True,
        }

        sc2 = compute_step_scalars(opt.config, step=2, lr_override=1e-3)
        st_t2, _ = adamw_mod._make_fp32_scalar_tuples(sc2, mx)
        rw2, rm2, rv2, rp2 = ref_fn(rw1, rm1, rv1, _FakeArray(g2_np.copy(), out_dtype), *st_t2)
        w2, m2, v2 = opt.fp32_state["embed_tokens"]
        assert np.array_equal(w2.arr, rw2.arr)
        assert np.array_equal(m2.arr, rm2.arr)
        assert np.array_equal(v2.arr, rv2.arr)
        assert np.array_equal(model.params["embed_tokens"].arr, rp2.arr)
        assert model.params["embed_tokens"].dtype == out_dtype

    _run_large_parity("bfloat16")
    _run_large_parity("float32")

    # Small island (< 256) keeps the single 4-output shapeless=True compiled fast path.
    calls.clear()
    stage_hooks.clear()
    eval_hooks.clear()
    small_model = types.SimpleNamespace(
        params={"ln": _FakeArray(np.ones((128,), dtype=np.float32), "bfloat16")},
        trainable_parameters=lambda: small_model.params,
        update=lambda upd: small_model.params.update(upd),
    )
    opt_small = ZipSRAdamW(learning_rate=1e-3, weight_decay=0.0, eval_chunk_size=8)
    opt_small.step_model(
        small_model,
        {"ln": _FakeArray(np.full((128,), 0.1, dtype=np.float32), "bfloat16")},
        consume_grads=True,
    )
    assert calls == [("_core", True, True)]

    # Direct _step_fp32_param drops incoming p and g refs before mx.eval.
    direct_checks: list[bool] = []
    p_ref_holder: list[weakref.ref[Any]] = []
    g_ref_holder: list[weakref.ref[Any]] = []

    def _track(val: float, holder: list[weakref.ref[Any]]) -> _FakeArray:
        obj = _FakeArray(np.full((4, 128), val, dtype=np.float32), "bfloat16")
        holder.append(weakref.ref(obj))
        return obj

    def _call_direct() -> Any:
        opt_d = ZipSRAdamW(learning_rate=1e-3, weight_decay=0.05)
        sc = compute_step_scalars(opt_d.config, step=1, lr_override=1e-3)
        st_t, _ = adamw_mod._make_fp32_scalar_tuples(sc, mx)
        eval_hooks.append(
            lambda _args: direct_checks.append(
                p_ref_holder[0]() is None and g_ref_holder[0]() is None
            )
        )
        return opt_d._step_fp32_param(
            "embed_tokens",
            _track(1.0, p_ref_holder),
            _track(0.1, g_ref_holder),
            st_t,
            mx,
        )

    _call_direct()
    assert direct_checks == [True]
