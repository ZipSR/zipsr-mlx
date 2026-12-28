# Copyright 2026 A2O Labs (Apache-2.0).
"""Real-arithmetic NumPy CPU backend replicating MLX array, Optimizer, and oracle semantics."""

from __future__ import annotations

import contextlib
import sys
import types
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np

from zipsr_mlx.core.constants import bf16_u16_to_fp32_np
from zipsr_mlx.core.emb_rowv_oracle import step_emb_rowv_bf16g_cpu_ref, step_emb_rowv_cpu_ref
from zipsr_mlx.core.muon_oracle import step_muon_bf16_sr_writeback_cpu_ref
from zipsr_mlx.core.oracle import (
    step_adamw_bf16g_cpu_ref,
    step_adamw_cpu_ref,
    step_muon_int8_cpu_ref,
)
from zipsr_mlx.core.policy import ZipSRConfig

_NP_DTYPES: dict[str, Any] = {
    "bfloat16": np.uint16,
    "float16": np.float16,
    "float32": np.float32,
    "uint8": np.uint8,
    "int8": np.int8,
    "uint16": np.uint16,
    "int32": np.int32,
    "uint32": np.uint32,
    "uint64": np.uint64,
    "bool": np.bool_,
}


def round_fp32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    is_nan = ((u32 & 0x7F800000) == 0x7F800000) & ((u32 & 0x007FFFFF) != 0)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = ((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)) << np.uint32(16)
    return (
        np.where(is_nan, np.uint32(0x7FC00000), rounded).astype(np.uint32) >> np.uint32(16)
    ).astype(np.uint16)


def _as_raw(val: Any) -> np.ndarray:
    if isinstance(val, CpuMxArray):
        return val._data if val.dtype != "bfloat16" else bf16_u16_to_fp32_np(val._data)
    return np.asarray(val)


def _wrap_dtype(arr: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == "bfloat16":
        return arr.astype(np.uint16) if arr.dtype == np.uint16 else round_fp32_to_bf16_u16(arr)
    return np.asarray(arr, dtype=_NP_DTYPES[dtype])


def _infer_dtype(val: Any) -> str:
    if isinstance(val, CpuMxArray):
        return val.dtype
    dt = np.asarray(val).dtype
    for name in ("uint8", "int8", "uint16", "int32", "uint32", "uint64", "float16", "bool"):
        if dt == np.dtype(_NP_DTYPES[name]):
            return name
    return "float32"


class CpuMxArray:
    """CPU-backed tensor matching MLX array arithmetic, bitcasts, and BF16 RNE rounding."""

    def __init__(self, data: Any, dtype: str = "float32") -> None:
        self.dtype = dtype
        if isinstance(data, CpuMxArray):
            self._data = data._data.copy()
        else:
            raw = np.asarray(data)
            if dtype == "bfloat16" and raw.dtype == np.uint16:
                self._data = raw.copy()
            else:
                self._data = _wrap_dtype(raw, dtype).copy()
        self.shape = tuple(int(s) for s in self._data.shape)
        self.size = int(self._data.size)
        self.ndim = int(self._data.ndim)
        self.nbytes = int(self._data.nbytes)

    @property
    def T(self) -> CpuMxArray:
        return CpuMxArray(np.ascontiguousarray(self._data.T), self.dtype)

    def as_numpy(self) -> np.ndarray:
        return self._data.copy()

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        arr = self._data.copy() if copy else self._data
        return arr if dtype is None else np.asarray(arr, dtype=dtype)

    def item(self) -> Any:
        return self._data.item()

    def reshape(self, shape: tuple[int, ...] | int) -> CpuMxArray:
        return CpuMxArray(self._data.reshape(shape), self.dtype)

    def astype(self, dtype: str) -> CpuMxArray:
        if dtype == self.dtype:
            return CpuMxArray(self._data.copy(), dtype)
        if self.dtype == "bfloat16":
            src = bf16_u16_to_fp32_np(self._data)
            return CpuMxArray(_wrap_dtype(src, dtype), dtype)
        return CpuMxArray(_wrap_dtype(self._data, dtype), dtype)

    def view(self, dtype: str) -> CpuMxArray:
        if dtype == "bfloat16":
            return CpuMxArray(self._data.view(np.uint16), "bfloat16")
        return CpuMxArray(self._data.view(_NP_DTYPES[dtype]), dtype)

    def _bin(
        self, other: Any, op: Callable[[Any, Any], Any], out_dt: str | None = None
    ) -> CpuMxArray:
        lhs = _as_raw(self)
        rhs = _as_raw(other)
        res = op(lhs, rhs)
        dt = out_dt if out_dt is not None else self.dtype
        return CpuMxArray(res, dt)

    def __add__(self, other: Any) -> CpuMxArray:
        return self._bin(other, np.add)

    def __radd__(self, other: Any) -> CpuMxArray:
        return CpuMxArray(np.add(_as_raw(other), _as_raw(self)), self.dtype)

    def __sub__(self, other: Any) -> CpuMxArray:
        return self._bin(other, np.subtract)

    def __rsub__(self, other: Any) -> CpuMxArray:
        return CpuMxArray(np.subtract(_as_raw(other), _as_raw(self)), self.dtype)

    def __mul__(self, other: Any) -> CpuMxArray:
        return self._bin(other, np.multiply)

    def __rmul__(self, other: Any) -> CpuMxArray:
        return CpuMxArray(np.multiply(_as_raw(other), _as_raw(self)), self.dtype)

    def __truediv__(self, other: Any) -> CpuMxArray:
        return self._bin(other, np.divide, "float32")

    def __rtruediv__(self, other: Any) -> CpuMxArray:
        return CpuMxArray(np.divide(_as_raw(other), _as_raw(self)), "float32")

    def __pow__(self, other: Any) -> CpuMxArray:
        return self._bin(other, np.power, "float32")

    def __floordiv__(self, other: Any) -> CpuMxArray:
        return self._bin(other, np.floor_divide, self.dtype)

    def __mod__(self, other: Any) -> CpuMxArray:
        return self._bin(other, np.remainder, self.dtype)

    def __neg__(self) -> CpuMxArray:
        return CpuMxArray(np.negative(_as_raw(self)), self.dtype)

    def __lt__(self, other: Any) -> CpuMxArray:
        return self._bin(other, np.less, "bool")

    def __le__(self, other: Any) -> CpuMxArray:
        return self._bin(other, np.less_equal, "bool")

    def __gt__(self, other: Any) -> CpuMxArray:
        return self._bin(other, np.greater, "bool")

    def __ge__(self, other: Any) -> CpuMxArray:
        return self._bin(other, np.greater_equal, "bool")

    def __eq__(self, other: Any) -> CpuMxArray:  # type: ignore[override]
        return self._bin(other, np.equal, "bool")

    def __and__(self, other: Any) -> CpuMxArray:
        return self._bin(other, np.bitwise_and, "bool")

    def __getitem__(self, key: Any) -> CpuMxArray:
        if isinstance(key, CpuMxArray):
            return CpuMxArray(self._data[key._data], self.dtype)
        return CpuMxArray(self._data[key], self.dtype)

    def __setitem__(self, key: Any, value: Any) -> None:
        self._data[key] = _wrap_dtype(_as_raw(value), self.dtype)


class _BaseOptimizer:
    """Faithful MLX Optimizer base whose `.state` setter sets `_initialized = True`."""

    def __init__(self, schedulers: dict[str, Callable[[Any], Any]] | None = None) -> None:
        self._initialized = False
        self._state: dict[str, Any] = {"step": CpuMxArray(0, "uint64")}
        self._schedulers: dict[str, Callable[[Any], Any]] = dict(schedulers or {})

    @property
    def state(self) -> dict[str, Any]:
        return self._state

    @state.setter
    def state(self, value: dict[str, Any]) -> None:
        self._state = value
        self._initialized = True

    @property
    def step(self) -> CpuMxArray:
        return self._state["step"]

    @property
    def learning_rate(self) -> CpuMxArray:
        return self._state["learning_rate"]

    @learning_rate.setter
    def learning_rate(self, value: Any) -> None:
        self._state["learning_rate"] = (
            value if isinstance(value, CpuMxArray) else CpuMxArray(value, "float32")
        )

    def update(self, model: Any, gradients: dict[str, Any]) -> None:
        model.update(self.apply_gradients(gradients, model.parameters()))  # type: ignore[attr-defined]


class CpuMlxBackend:
    """Oracle-backed MLX module bundle for zero-mock CPU testing."""

    def __init__(self) -> None:
        self.eval_count = 0
        self.compile_calls: list[bool] = []
        self.kernel_launches: list[dict[str, Any]] = []
        self.mx = self._build_mx_module()
        self.nn = self._build_nn_module()
        self.optimizers = self._build_optimizers_module()
        self.utils = self._build_utils_module()
        self.mlx = types.ModuleType("mlx")
        self.mlx.core = self.mx  # type: ignore[attr-defined]
        self.mlx.nn = self.nn  # type: ignore[attr-defined]
        self.mlx.optimizers = self.optimizers  # type: ignore[attr-defined]
        self.mlx.utils = self.utils  # type: ignore[attr-defined]

    def _run_adamw_kernel(self, kname: str, lkw: dict[str, Any]) -> tuple[CpuMxArray, ...]:
        ins = lkw["inputs"]
        dims = ins[6].as_numpy().astype(np.uint32)
        fp = ins[7].as_numpy().astype(np.float32)
        st_u = ins[8].as_numpy().astype(np.uint32)
        seed = int(dims[1]) | (int(dims[2]) << 32)
        step = max(1, int(st_u[0]) | (int(st_u[1]) << 32))
        cfg = ZipSRConfig(
            learning_rate=float(fp[0]), beta1=float(fp[1]), beta2=float(fp[2]),
            eps=float(fp[3]), weight_decay=float(fp[4]),
            use_cautious=bool(dims[3]), m_nf4_sr=bool(dims[4]), n_rounds=int(dims[5]), seed=seed,
        )  # fmt: skip
        p_u16, mq, ms, vq, vs = (ins[i].as_numpy() for i in (0, 2, 3, 4, 5))
        if "bf16g" in kname:
            outs = step_adamw_bf16g_cpu_ref(
                p_u16, ins[1].as_numpy(), mq, ms, vq, vs, step=step, cfg=cfg
            )
        else:
            outs = step_adamw_cpu_ref(p_u16, ins[1].as_numpy(), mq, ms, vq, vs, step=step, cfg=cfg)
        return (
            CpuMxArray(outs[0], "uint16"), CpuMxArray(outs[1], "uint8"),
            CpuMxArray(outs[2], "float32"), CpuMxArray(outs[3], "uint8"),
            CpuMxArray(outs[4], "float32"),
        )  # fmt: skip

    def _run_emb_kernel(self, kname: str, lkw: dict[str, Any]) -> tuple[CpuMxArray, ...]:
        ins = lkw["inputs"]
        dims = ins[5].as_numpy().astype(np.uint32)
        fp = ins[6].as_numpy().astype(np.float32)
        st_u = ins[7].as_numpy().astype(np.uint32)
        seed = int(dims[3]) | (int(dims[4]) << 32)
        step = max(1, int(st_u[0]) | (int(st_u[1]) << 32))
        cfg = ZipSRConfig(
            learning_rate=float(fp[0]), beta1=float(fp[1]), beta2=float(fp[3]),
            eps=float(fp[7]), weight_decay=(float(fp[8]) / float(fp[0]) if float(fp[0]) else 0.0),
            n_rounds=int(dims[6]), seed=seed, emb_state_mode="row_v_int8_m",
        )  # fmt: skip
        p_u16, vr, mq, ms = (ins[i].as_numpy() for i in (0, 2, 3, 4))
        if "bf16g" in kname:
            outs = step_emb_rowv_bf16g_cpu_ref(
                p_u16, ins[1].as_numpy(), vr, mq, ms, step=step, cfg=cfg
            )
        else:
            outs = step_emb_rowv_cpu_ref(p_u16, ins[1].as_numpy(), vr, mq, ms, step=step, cfg=cfg)
        return (
            CpuMxArray(outs[0], "uint16"), CpuMxArray(outs[1], "float32"),
            CpuMxArray(outs[2], "int8"), CpuMxArray(outs[3], "float32"),
        )  # fmt: skip

    def _run_muon_kernel(self, kname: str, lkw: dict[str, Any]) -> tuple[CpuMxArray, ...]:
        ins = lkw["inputs"]
        if "wb" in kname or "writeback" in kname:
            fp, up = ins[3].as_numpy().astype(np.float32), ins[4].as_numpy().astype(np.uint32)
            seed = int(up[0]) | (int(up[1]) << 32)
            step = max(1, int(up[2]) | (int(up[3]) << 32))
            p_new = step_muon_bf16_sr_writeback_cpu_ref(
                ins[0].as_numpy(), ins[1].as_numpy(), decay=float(fp[0]), eff_lr=float(fp[1]),
                seed=seed, step=step, n_rounds=int(up[5]), use_cwd=bool(up[4]),
                o_is_bf16_u16=("bf16o" in kname),
            )  # fmt: skip
            return (CpuMxArray(p_new, "uint16"),)
        fp, up = ins[4].as_numpy().astype(np.float32), ins[5].as_numpy().astype(np.uint32)
        g_raw = bf16_u16_to_fp32_np(ins[0].as_numpy()) if "bf16g" in kname else ins[0].as_numpy()
        mq, ms, upd = step_muon_int8_cpu_ref(
            g_raw, ins[1].as_numpy(), ins[2].as_numpy(),
            beta=float(fp[0]), is_first=bool(up[0]), nesterov=bool(up[1]),
        )  # fmt: skip
        return (CpuMxArray(mq, "int8"), CpuMxArray(ms, "uint8"), CpuMxArray(upd, "uint16"))

    def _metal_kernel(self, **kwargs: Any) -> Any:
        kname = str(kwargs["name"])

        def _launch(**lkw: Any) -> tuple[CpuMxArray, ...]:
            self.kernel_launches.append({"name": kname, **lkw})
            if "emb_rowv" in kname:
                return self._run_emb_kernel(kname, lkw)
            if "muon" in kname:
                return self._run_muon_kernel(kname, lkw)
            return self._run_adamw_kernel(kname, lkw)

        return _launch

    def _build_mx_module(self) -> types.ModuleType:
        mx = types.ModuleType("mlx.core")
        for dt in _NP_DTYPES:
            setattr(mx, dt, dt)
        mx.array = lambda val, dtype=None: CpuMxArray(
            val, _infer_dtype(val) if dtype is None else dtype
        )  # type: ignore[attr-defined]
        mx.zeros = lambda shape, dtype="float32": CpuMxArray(
            np.zeros(shape, _NP_DTYPES[dtype]), dtype
        )  # type: ignore[attr-defined]
        mx.zeros_like = lambda a: CpuMxArray(np.zeros_like(a._data), a.dtype)  # type: ignore[attr-defined]
        mx.full = lambda shape, val, dtype="float32": CpuMxArray(
            np.full(shape, val, _NP_DTYPES[dtype]), dtype
        )  # type: ignore[attr-defined]
        mx.stack = lambda items: CpuMxArray(np.stack([x._data for x in items]), items[0].dtype)  # type: ignore[attr-defined]
        mx.contiguous = lambda a: CpuMxArray(np.ascontiguousarray(a._data), a.dtype)  # type: ignore[attr-defined]
        mx.sqrt = lambda a: CpuMxArray(np.sqrt(np.maximum(_as_raw(a), 0.0)), "float32")  # type: ignore[attr-defined]
        mx.exp = lambda a: CpuMxArray(np.exp(_as_raw(a)), "float32")  # type: ignore[attr-defined]
        mx.expm1 = lambda a: CpuMxArray(np.expm1(_as_raw(a)), "float32")  # type: ignore[attr-defined]
        mx.sum = lambda a, axis=None, keepdims=False: CpuMxArray(
            np.sum(_as_raw(a), axis=axis, keepdims=keepdims), "float32"
        )  # type: ignore[attr-defined]
        mx.mean = lambda a, axis=None, keepdims=False: CpuMxArray(
            np.mean(_as_raw(a), axis=axis, keepdims=keepdims), "float32"
        )  # type: ignore[attr-defined]
        mx.max = lambda a, axis=None, keepdims=False: CpuMxArray(
            np.max(_as_raw(a), axis=axis, keepdims=keepdims), "float32"
        )  # type: ignore[attr-defined]
        mx.maximum = lambda a, b: CpuMxArray(np.maximum(_as_raw(a), _as_raw(b)), "float32")  # type: ignore[attr-defined]
        mx.minimum = lambda a, b: CpuMxArray(np.minimum(_as_raw(a), _as_raw(b)), "float32")  # type: ignore[attr-defined]
        mx.matmul = lambda a, b: CpuMxArray(_as_raw(a) @ _as_raw(b), "float32")  # type: ignore[attr-defined]
        mx.where = lambda c, x, y: CpuMxArray(
            np.where(_as_raw(c), _as_raw(x), _as_raw(y)),
            x.dtype
            if isinstance(x, CpuMxArray)
            else (y.dtype if isinstance(y, CpuMxArray) else "float32"),
        )  # type: ignore[attr-defined]
        mx.take = lambda a, idx, axis=0: CpuMxArray(
            np.take(_as_raw(a), _as_raw(idx).astype(np.int64), axis=axis), a.dtype
        )  # type: ignore[attr-defined]
        mx.arange = lambda n, dtype="int32": CpuMxArray(
            np.arange(int(n), dtype=_NP_DTYPES[dtype]), dtype
        )  # type: ignore[attr-defined]
        mx.abs = lambda a: CpuMxArray(np.abs(_as_raw(a)), a.dtype)  # type: ignore[attr-defined]
        mx.floor = lambda a: CpuMxArray(np.floor(_as_raw(a)), "float32")  # type: ignore[attr-defined]
        mx.log2 = lambda a: CpuMxArray(np.log2(_as_raw(a)), "float32")  # type: ignore[attr-defined]
        mx.power = lambda a, b: CpuMxArray(np.power(_as_raw(a), _as_raw(b)), "float32")  # type: ignore[attr-defined]
        mx.clip = lambda a, lo, hi: CpuMxArray(
            np.clip(_as_raw(a), _as_raw(lo), _as_raw(hi)), "float32"
        )  # type: ignore[attr-defined]
        mx.round = lambda a: CpuMxArray(np.round(_as_raw(a)), "float32")  # type: ignore[attr-defined]
        mx.repeat = lambda a, reps, axis=0: CpuMxArray(
            np.repeat(_as_raw(a), reps, axis=axis), a.dtype
        )  # type: ignore[attr-defined]
        mx.pad = lambda a, pw: CpuMxArray(np.pad(_as_raw(a), pw), a.dtype)  # type: ignore[attr-defined]
        mx.swapaxes = lambda a, a1, a2: CpuMxArray(np.swapaxes(_as_raw(a), a1, a2), a.dtype)  # type: ignore[attr-defined]
        mx.reshape = lambda a, sh: a.reshape(sh)  # type: ignore[attr-defined]
        mx.eval = lambda *_a: setattr(self, "eval_count", self.eval_count + 1)  # type: ignore[attr-defined]
        mx.compile = lambda fn, shapeless=False: self.compile_calls.append(bool(shapeless)) or fn  # type: ignore[attr-defined]
        fast = types.ModuleType("mlx.core.fast")
        fast.metal_kernel = self._metal_kernel  # type: ignore[attr-defined]
        mx.fast = fast  # type: ignore[attr-defined]
        return mx

    def _build_nn_module(self) -> types.ModuleType:
        nn = types.ModuleType("mlx.nn")
        nn.Module = dict  # type: ignore[attr-defined]
        return nn

    def _build_optimizers_module(self) -> types.ModuleType:
        opt = types.ModuleType("mlx.optimizers")
        opt.Optimizer = _BaseOptimizer  # type: ignore[attr-defined]
        return opt

    def _build_utils_module(self) -> types.ModuleType:
        utils = types.ModuleType("mlx.utils")

        def _flatten(tree: Any, prefix: str = "") -> list[tuple[str, Any]]:
            out: list[tuple[str, Any]] = []
            if isinstance(tree, dict):
                for k, v in tree.items():
                    key = f"{prefix}.{k}" if prefix else str(k)
                    out.extend(_flatten(v, key) if isinstance(v, (dict, list)) else [(key, v)])
            elif isinstance(tree, list):
                for i, v in enumerate(tree):
                    key = f"{prefix}.{i}" if prefix else str(i)
                    out.extend(_flatten(v, key) if isinstance(v, (dict, list)) else [(key, v)])
            return out

        def _unflatten(items: list[tuple[str, Any]]) -> dict[str, Any]:
            root: dict[str, Any] = {}
            for path, val in items:
                parts = path.split(".")
                cur = root
                for p in parts[:-1]:
                    cur = cur.setdefault(p, {})
                cur[parts[-1]] = val
            return root

        utils.tree_flatten = _flatten  # type: ignore[attr-defined]
        utils.tree_unflatten = _unflatten  # type: ignore[attr-defined]
        return utils


@contextlib.contextmanager
def install_cpu_mlx_backend() -> Iterator[CpuMlxBackend]:
    """Temporarily mount the real-arithmetic NumPy CPU backend onto sys.modules."""
    backend = CpuMlxBackend()
    names = ("mlx", "mlx.core", "mlx.core.fast", "mlx.nn", "mlx.optimizers", "mlx.utils")
    saved = {n: sys.modules.get(n) for n in names}
    mods = {
        "mlx": backend.mlx,
        "mlx.core": backend.mx,
        "mlx.core.fast": backend.mx.fast,
        "mlx.nn": backend.nn,
        "mlx.optimizers": backend.optimizers,
        "mlx.utils": backend.utils,
    }
    sys.modules.update(mods)
    try:
        yield backend
    finally:
        for n in names:
            if saved[n] is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = saved[n]  # type: ignore[assignment]
