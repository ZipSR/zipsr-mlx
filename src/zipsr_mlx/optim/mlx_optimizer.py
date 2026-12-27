# Copyright 2026 ZipSR-MLX Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Pure-functional mlx.optimizers.Optimizer adapter for full-graph mx.compile (D-8)."""

from __future__ import annotations

import dataclasses
import importlib
from typing import TYPE_CHECKING, Any, Callable, Union

from ..core.policy import (
    FP32IslandFn,
    ZipSRConfig,
    compute_cautious_min_phi,
    is_fp32_island,
    is_no_decay_param,
)
from ..kernels.metal_dispatch import build_adamw_dims_seed_flags, get_adamw_kernel
from .adamw import _group_tied_params, _stable_param_seed, _sum_tied_grads

LrOrSchedule = Union[float, Callable[[Any], Any]]

if TYPE_CHECKING:

    class _OptimizerBase:
        _initialized: bool
        _state: dict[str, Any]
        _schedulers: dict[str, Callable[[Any], Any]]

        def __init__(self, schedulers: dict[str, Callable[[Any], Any]] | None = None) -> None: ...

        @property
        def state(self) -> dict[str, Any]: ...

        @state.setter
        def state(self, state: dict[str, Any]) -> None: ...

        @property
        def step(self) -> Any: ...

        @property
        def learning_rate(self) -> Any: ...

        @learning_rate.setter
        def learning_rate(self, learning_rate: Any) -> None: ...

        def update(self, model: Any, gradients: dict[str, Any]) -> None: ...

        def _maybe_schedule(self, name: str, param: Any) -> None: ...

else:
    try:
        from mlx.optimizers import Optimizer as _OptimizerBase
    except ImportError:

        class _OptimizerBase:
            """Minimal CPU fallback matching mlx.optimizers.Optimizer when mlx is absent."""

            def __init__(self, schedulers: dict[str, Callable[[Any], Any]] | None = None) -> None:
                mx = _import_mx()
                self._initialized = False
                self._state: dict[str, Any] = {"step": mx.array(0, dtype=mx.uint64)}
                self._schedulers: dict[str, Callable[[Any], Any]] = dict(schedulers or {})

            @property
            def state(self) -> dict[str, Any]:
                return self._state

            @state.setter
            def state(self, state: dict[str, Any]) -> None:
                self._initialized = False
                self._state = state

            @property
            def step(self) -> Any:
                return self._state["step"]

            @property
            def learning_rate(self) -> Any:
                return self._state["learning_rate"]

            @learning_rate.setter
            def learning_rate(self, learning_rate: Any) -> None:
                mx = _import_mx()
                self._state["learning_rate"] = mx.array(learning_rate)

            def update(self, model: Any, gradients: dict[str, Any]) -> None:
                model.update(self.apply_gradients(gradients, model))

            def _maybe_schedule(self, name: str, param: Any) -> None:
                mx = _import_mx()
                if callable(param):
                    self._schedulers[name] = param
                    self._state[name] = param(self.step)
                else:
                    self._state[name] = mx.array(param)


def _import_mx() -> Any:
    import mlx.core as mx

    return mx


def _try_load_cpp_extension() -> Any | None:
    """Optionally load compiled zipsr_mlx_ext; return None to fall back seamlessly."""
    try:
        mod = importlib.import_module("zipsr_mlx_ext")
    except (ImportError, OSError):
        return None
    if not callable(getattr(mod, "zipsr_inplace_step", None)):
        return None
    return mod


def _is_leaf_array(obj: Any) -> bool:
    return not isinstance(obj, (dict, list, tuple))


def _has_restored_state(st: dict[str, Any]) -> bool:
    return ("w32" in st) or ("mq" in st)


def _skeleton_seq_item(val: Any, existing: Any) -> Any:
    if val is None:
        return existing
    if _is_leaf_array(val):
        return existing if isinstance(existing, dict) else {}
    return _ensure_state_skeleton(val, existing)


def _ensure_state_skeleton(params: Any, state: Any) -> Any:
    if isinstance(params, dict):
        target = state if isinstance(state, dict) else {}
        for k, v in params.items():
            if v is None:
                continue
            if _is_leaf_array(v):
                target.setdefault(k, {})
            else:
                target[k] = _ensure_state_skeleton(v, target.get(k))
        return target
    if isinstance(params, (list, tuple)):
        cur = list(state) if isinstance(state, (list, tuple)) else []
        out = [
            _skeleton_seq_item(v, cur[i] if i < len(cur) else None) for i, v in enumerate(params)
        ]
        return type(params)(out)
    return state if isinstance(state, dict) else {}


def _stack_1d(mx: Any, items: list[Any], dtype: Any) -> Any:
    casted = [x.astype(dtype) if hasattr(x, "astype") else mx.array(x, dtype=dtype) for x in items]
    stack_fn = getattr(mx, "stack", None)
    if callable(stack_fn):
        return stack_fn(casted)
    return mx.array(casted, dtype=dtype)


@dataclasses.dataclass
class _GraphStepContext:
    fparams_decay: Any
    fparams_nodecay: Any
    step_u: Any
    fp32_decay: tuple[Any, ...]
    fp32_nodecay: tuple[Any, ...]
    min_phi: Any
    mx: Any


def _compute_bias_correction(step_f32: Any, cfg: ZipSRConfig, mx: Any) -> tuple[Any, Any]:
    one = mx.array(1.0, dtype=mx.float32)
    floor = mx.array(1e-30, dtype=mx.float32)
    b1 = mx.array(cfg.beta1, dtype=mx.float32)
    b2 = mx.array(cfg.beta2, dtype=mx.float32)
    bc1 = mx.maximum(one - mx.power(b1, step_f32), floor)
    bc2 = mx.maximum(one - mx.power(b2, step_f32), floor)
    return one / bc1, one / mx.sqrt(bc2)


def _build_step_u_graph(step_u64: Any, mx: Any) -> Any:
    lo = step_u64.astype(mx.uint32)
    hi = (step_u64 // mx.array(4294967296, dtype=mx.uint64)).astype(mx.uint32)
    is_first = (step_u64 == mx.array(1, dtype=mx.uint64)).astype(mx.uint32)
    return _stack_1d(mx, [lo, hi, is_first], mx.uint32)


def _build_fparams_pair(
    lr_f32: Any,
    inv_bc1: Any,
    inv_sqrt_bc2: Any,
    cfg: ZipSRConfig,
    mx: Any,
) -> tuple[Any, Any, Any]:
    wd = mx.array(cfg.weight_decay, dtype=mx.float32)
    zero = mx.array(0.0, dtype=mx.float32)
    lr_wd = lr_f32 * wd
    min_phi = mx.array(compute_cautious_min_phi(cfg.cautious_max_scale, cfg.block_size), mx.float32)
    head = [
        lr_f32,
        mx.array(cfg.beta1, dtype=mx.float32),
        mx.array(cfg.beta2, dtype=mx.float32),
        mx.array(cfg.eps, dtype=mx.float32),
    ]
    tail = [
        inv_bc1,
        inv_sqrt_bc2,
        mx.array(1.0 - cfg.beta1, dtype=mx.float32),
        mx.array(1.0 - cfg.beta2, dtype=mx.float32),
    ]
    return (
        _stack_1d(mx, [*head, wd, *tail, lr_wd, min_phi], mx.float32),
        _stack_1d(mx, [*head, zero, *tail, zero, min_phi], mx.float32),
        lr_wd,
    )


def _build_graph_step_ctx(
    step_u64: Any, lr_arr: Any, cfg: ZipSRConfig, mx: Any
) -> _GraphStepContext:
    safe_step = mx.maximum(step_u64, mx.array(1, dtype=mx.uint64))
    lr_f32 = (
        lr_arr.astype(mx.float32) if hasattr(lr_arr, "astype") else mx.array(lr_arr, mx.float32)
    )
    inv_bc1, inv_sqrt_bc2 = _compute_bias_correction(safe_step.astype(mx.float32), cfg, mx)
    fp_dec, fp_nd, lr_wd = _build_fparams_pair(lr_f32, inv_bc1, inv_sqrt_bc2, cfg, mx)
    fp32_base = (
        mx.array(cfg.beta1, dtype=mx.float32),
        mx.array(1.0 - cfg.beta1, dtype=mx.float32),
        mx.array(cfg.beta2, dtype=mx.float32),
        mx.array(1.0 - cfg.beta2, dtype=mx.float32),
        inv_bc1,
        inv_sqrt_bc2,
        mx.array(cfg.eps, dtype=mx.float32),
        lr_f32,
    )
    return _GraphStepContext(
        fparams_decay=fp_dec,
        fparams_nodecay=fp_nd,
        step_u=_build_step_u_graph(safe_step, mx),
        fp32_decay=(*fp32_base, lr_wd),
        fp32_nodecay=(*fp32_base, mx.array(0.0, dtype=mx.float32)),
        min_phi=mx.array(
            compute_cautious_min_phi(cfg.cautious_max_scale, cfg.block_size), mx.float32
        ),
        mx=mx,
    )


def _flatten_param_leaves(node: Any, prefix: str = "") -> list[tuple[str, Any]]:
    out: list[tuple[str, Any]] = []
    if isinstance(node, dict):
        for k, v in node.items():
            if v is None:
                continue
            path = f"{prefix}.{k}" if prefix else str(k)
            if _is_leaf_array(v):
                out.append((path, v))
            else:
                out.extend(_flatten_param_leaves(v, path))
        return out
    if isinstance(node, (list, tuple)):
        for i, v in enumerate(node):
            if v is None:
                continue
            path = f"{prefix}.{i}" if prefix else str(i)
            if _is_leaf_array(v):
                out.append((path, v))
            else:
                out.extend(_flatten_param_leaves(v, path))
        return out
    if node is not None:
        out.append((prefix or "_single", node))
    return out


def _apply_fp32_graph(
    g: Any,
    p: Any,
    st: dict[str, Any],
    sc: tuple[Any, ...],
    mx: Any,
    *,
    use_cautious: bool = False,
    min_phi: Any = None,
) -> Any:
    g32 = g.astype(mx.float32)
    m_new = sc[0] * st["m32"] + sc[1] * g32
    v_new = sc[2] * st["v32"] + sc[3] * (g32 * g32)
    denom = mx.sqrt(v_new) * sc[5] + sc[6]
    upd = (m_new * sc[4]) / denom
    if use_cautious:
        aligned = (m_new * g32) > 0.0
        phi_floor = mx.array(0.25, dtype=mx.float32) if min_phi is None else min_phi
        phi = mx.maximum(mx.mean(aligned.astype(mx.float32)), phi_floor)
        upd = mx.where(aligned, upd / phi, mx.array(0.0, dtype=mx.float32))
    w_new = st["w32"] - sc[8] * st["w32"] - sc[7] * upd
    st["w32"], st["m32"], st["v32"] = w_new, m_new, v_new
    return w_new.astype(p.dtype)


class ZipSRAdamWMLX(_OptimizerBase):
    """Pure-functional ``mlx.optimizers.Optimizer`` for full-graph ``mx.compile`` training.

    Eliminates per-leaf ``mx.eval()`` synchronization so ``partial(mx.compile, inputs=state,
    outputs=state, shapeless=True)`` compiles the forward, backward, and all optimizer leaf
    updates into a single lazy GPU graph evaluation per step. Uses the compiled C++
    ``zipsr_mlx_ext`` zero-CoW Primitive when available and falls back seamlessly to the
    ``v0.1.4`` pure-Python/Metal ``mx.fast.metal_kernel`` path when the extension is absent.
    """

    def __init__(
        self,
        learning_rate: LrOrSchedule = 1e-4,
        *,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        use_cautious: bool = True,
        m_nf4_sr: bool = False,
        n_rounds: int = 7,
        seed: int = 42,
        cautious_max_scale: float | None = None,
        fp32_island_fn: FP32IslandFn | None = None,
        fp32_island_cautious: bool = False,
        use_cpp_extension: bool = True,
    ) -> None:
        super().__init__()
        base_lr = 0.0 if callable(learning_rate) else float(learning_rate)
        self.config = ZipSRConfig(
            learning_rate=base_lr,
            beta1=float(betas[0]),
            beta2=float(betas[1]),
            eps=float(eps),
            weight_decay=float(weight_decay),
            use_cautious=bool(use_cautious),
            m_nf4_sr=bool(m_nf4_sr),
            n_rounds=int(n_rounds),
            seed=int(seed),
            cautious_max_scale=cautious_max_scale,
        )
        self._fp32_island_fn = fp32_island_fn
        self._fp32_island_cautious = bool(fp32_island_cautious)
        self._ext = _try_load_cpp_extension() if use_cpp_extension else None
        self._leaf_meta: dict[str, dict[str, Any]] = {}
        self._dims_cache: dict[tuple[str, int], Any] = {}
        self._tied_canonical: dict[str, list[str]] = {}
        self._alias_to_canonical: dict[str, str] = {}
        self._maybe_schedule("learning_rate", learning_rate)

    @property
    def using_cpp_extension(self) -> bool:
        """Return True when the compiled C++ zero-CoW Primitive extension is active."""
        return self._ext is not None

    def _classify_leaf(self, path: str, parameter: Any, mx: Any) -> dict[str, Any]:
        shape = tuple(parameter.shape)
        island = (parameter.dtype != mx.bfloat16) or is_fp32_island(
            path,
            shape,
            block_size=self.config.block_size,
            fp32_island_fn=self._fp32_island_fn,
        )
        return {
            "is_island": island,
            "no_decay": is_no_decay_param(path, shape),
            "seed": _stable_param_seed(self.config.seed, path),
        }

    def _allocate_leaf_state(
        self, meta: dict[str, Any], parameter: Any, state: dict[str, Any], mx: Any
    ) -> None:
        if meta["is_island"]:
            w32 = parameter.astype(mx.float32)
            state["w32"] = w32
            state["m32"] = mx.zeros_like(w32)
            state["v32"] = mx.zeros_like(w32)
            return
        numel = int(parameter.size)
        nb = numel // 128
        state["mq"] = mx.zeros((numel // 2,), dtype=mx.uint8)
        state["ms"] = mx.zeros((nb,), dtype=mx.float32)
        state["vq"] = mx.zeros((numel // 2,), dtype=mx.uint8)
        state["vs"] = mx.zeros((nb,), dtype=mx.float32)

    def _build_restored_meta(
        self, path: str, parameter: Any, state: dict[str, Any]
    ) -> dict[str, Any]:
        shape = tuple(parameter.shape)
        return {
            "is_island": "w32" in state,
            "no_decay": is_no_decay_param(path, shape),
            "seed": _stable_param_seed(self.config.seed, path),
        }

    def _cache_trunk_dims(self, path: str, meta: dict[str, Any], parameter: Any, mx: Any) -> None:
        if meta["is_island"]:
            return
        numel = int(parameter.size)
        self._dims_cache[(path, numel)] = build_adamw_dims_seed_flags(
            numel, meta["seed"], self.config, mx
        )

    def _init_leaf_state(
        self, path: str, parameter: Any, state: dict[str, Any], mx: Any
    ) -> dict[str, Any]:
        canon = self._alias_to_canonical.get(path, path)
        if canon != path and canon in self._leaf_meta:
            meta = self._leaf_meta[canon]
            self._leaf_meta[path] = meta
            return meta
        if _has_restored_state(state):
            meta = self._build_restored_meta(path, parameter, state)
        else:
            meta = self._classify_leaf(path, parameter, mx)
            self._allocate_leaf_state(meta, parameter, state, mx)
        self._leaf_meta[path] = meta
        self._cache_trunk_dims(path, meta, parameter, mx)
        return meta

    def init_single(self, parameter: Any, state: dict[str, Any]) -> None:
        """Initialize single-leaf optimizer state lazily without mutating restored state."""
        if parameter is None or _has_restored_state(state):
            return
        mx = _import_mx()
        meta = self._classify_leaf("_single", parameter, mx)
        self._allocate_leaf_state(meta, parameter, state, mx)

    def _init_entry(self, path: str, val: Any, sub_state: Any, mx: Any) -> None:
        if val is None:
            return
        if _is_leaf_array(val):
            if isinstance(sub_state, dict):
                self._init_leaf_state(path, val, sub_state, mx)
            return
        self._walk_init(val, sub_state, path, mx)

    def _walk_init(self, params: Any, state: Any, prefix: str, mx: Any) -> None:
        if isinstance(params, dict):
            for k, v in params.items():
                if v is None:
                    continue
                path = f"{prefix}.{k}" if prefix else str(k)
                self._init_entry(path, v, state[k], mx)
            return
        if isinstance(params, (list, tuple)):
            for i, v in enumerate(params):
                if v is None:
                    continue
                path = f"{prefix}.{i}" if prefix else str(i)
                self._init_entry(path, v, state[i], mx)

    def init(self, parameters: dict[str, Any]) -> None:
        """Initialize optimizer state tree matching ``parameters`` with tied-param dedup."""
        mx = _import_mx()
        _ensure_state_skeleton(parameters, self._state)
        self._tied_canonical.clear()
        self._alias_to_canonical.clear()
        for paths, _param in _group_tied_params(_flatten_param_leaves(parameters)):
            canon = paths[0]
            self._tied_canonical[canon] = paths
            for p_name in paths:
                self._alias_to_canonical[p_name] = canon
        self._walk_init(parameters, self._state, "", mx)
        self._initialized = True

    def _get_trunk_dims(self, path: str, numel: int, mx: Any, seed: int | None) -> Any:
        dims_key = (path, numel)
        dims_arr = self._dims_cache.get(dims_key)
        if dims_arr is None:
            eff_seed = self._leaf_meta[path]["seed"] if seed is None else seed
            dims_arr = build_adamw_dims_seed_flags(numel, eff_seed, self.config, mx)
            self._dims_cache[dims_key] = dims_arr
        return dims_arr

    def _launch_trunk_graph(
        self,
        path: str,
        g: Any,
        p: Any,
        st: dict[str, Any],
        fp_arr: Any,
        ctx: _GraphStepContext,
        seed: int | None = None,
    ) -> Any:
        mx = ctx.mx
        numel = int(p.size)
        is_bf16_g = getattr(g, "dtype", None) == mx.bfloat16
        dims_arr = self._get_trunk_dims(path, numel, mx, seed)
        if self._ext is not None:
            g_in = g if is_bf16_g else g.astype(mx.float32)
            out = self._ext.zipsr_inplace_step(
                p,
                g_in,
                st["mq"],
                st["ms"],
                st["vq"],
                st["vs"],
                dims_arr,
                fp_arr,
                ctx.step_u,
                bf16_grad=is_bf16_g,
                use_cautious=1 if self.config.use_cautious else 0,
                m_nf4_sr=1 if self.config.m_nf4_sr else 0,
                n_rounds=self.config.n_rounds,
            )
            st["mq"], st["ms"], st["vq"], st["vs"] = out[1], out[2], out[3], out[4]
            return out[0]
        g_buf = (
            g.reshape((-1,)).view(mx.uint16) if is_bf16_g else g.reshape((-1,)).astype(mx.float32)
        )
        nb = numel // 128
        out = get_adamw_kernel(bf16_grad=is_bf16_g)(
            inputs=[
                p.reshape((-1,)).view(mx.uint16),
                g_buf,
                st["mq"],
                st["ms"],
                st["vq"],
                st["vs"],
                dims_arr,
                fp_arr,
                ctx.step_u,
            ],
            output_shapes=[(numel,), (numel // 2,), (nb,), (numel // 2,), (nb,)],
            output_dtypes=[mx.uint16, mx.uint8, mx.float32, mx.uint8, mx.float32],
            grid=(numel // 2, 1, 1),
            threadgroup=(64, 1, 1),
        )
        st["mq"], st["ms"], st["vq"], st["vs"] = out[1], out[2], out[3], out[4]
        return out[0].view(mx.bfloat16).reshape(p.shape)

    def _apply_leaf_with_meta(
        self,
        path: str,
        g: Any,
        p: Any,
        st: dict[str, Any],
        meta: dict[str, Any],
        ctx: _GraphStepContext,
    ) -> Any:
        if meta["is_island"]:
            sc = ctx.fp32_nodecay if meta["no_decay"] else ctx.fp32_decay
            return _apply_fp32_graph(
                g,
                p,
                st,
                sc,
                ctx.mx,
                use_cautious=(self._fp32_island_cautious and self.config.use_cautious),
                min_phi=ctx.min_phi,
            )
        fp_arr = ctx.fparams_nodecay if meta["no_decay"] else ctx.fparams_decay
        return self._launch_trunk_graph(path, g, p, st, fp_arr, ctx, seed=meta["seed"])

    def _apply_leaf(
        self, path: str, g: Any, p: Any, st: dict[str, Any], ctx: _GraphStepContext
    ) -> Any:
        if path not in self._leaf_meta or not st:
            meta = self._init_leaf_state(path, p, st, ctx.mx)
        else:
            meta = self._leaf_meta[path]
        return self._apply_leaf_with_meta(path, g, p, st, meta, ctx)

    def apply_single(self, gradient: Any, parameter: Any, state: dict[str, Any]) -> Any:
        """Apply one lazy graph update to a single parameter leaf (zero mx.eval)."""
        mx = _import_mx()
        step_u64 = mx.maximum(self.state["step"], mx.array(1, dtype=mx.uint64))
        ctx = _build_graph_step_ctx(step_u64, self.learning_rate, self.config, mx)
        if _has_restored_state(state):
            meta = self._build_restored_meta("_single", parameter, state)
        else:
            meta = self._classify_leaf("_single", parameter, mx)
            self._allocate_leaf_state(meta, parameter, state, mx)
        return self._apply_leaf_with_meta("_single", gradient, parameter, state, meta, ctx)

    def _apply_tied_leaf(
        self,
        path: str,
        g: Any,
        p: Any,
        st: dict[str, Any],
        ctx: _GraphStepContext,
        flat_g: dict[str, Any],
        updated_canon: dict[str, Any],
    ) -> Any:
        canon = self._alias_to_canonical.get(path, path)
        if canon in updated_canon:
            return updated_canon[canon]
        paths = self._tied_canonical.get(canon)
        eff_g = _sum_tied_grads(paths, flat_g, ctx.mx) if paths and len(paths) > 1 else g
        res = self._apply_leaf(canon, g if eff_g is None else eff_g, p, st, ctx)
        if paths and len(paths) > 1:
            updated_canon[canon] = res
        return res

    def _walk_apply(
        self,
        grads: Any,
        params: Any,
        state: Any,
        prefix: str,
        ctx: _GraphStepContext,
        flat_g: dict[str, Any],
        updated_canon: dict[str, Any],
    ) -> Any:
        if isinstance(grads, dict):
            out_d: dict[Any, Any] = {}
            for k, g in grads.items():
                if g is None:
                    continue
                path = f"{prefix}.{k}" if prefix else str(k)
                if _is_leaf_array(g):
                    canon = self._alias_to_canonical.get(path, path)
                    canon_st = self._lookup_state_by_path(canon, state[k])
                    out_d[k] = self._apply_tied_leaf(
                        path, g, params[k], canon_st, ctx, flat_g, updated_canon
                    )
                else:
                    out_d[k] = self._walk_apply(
                        g, params[k], state[k], path, ctx, flat_g, updated_canon
                    )
            return out_d
        if isinstance(grads, (list, tuple)):
            items: list[Any] = []
            for i, g in enumerate(grads):
                if g is None:
                    items.append(None)
                    continue
                path = f"{prefix}.{i}" if prefix else str(i)
                if _is_leaf_array(g):
                    canon = self._alias_to_canonical.get(path, path)
                    canon_st = self._lookup_state_by_path(canon, state[i])
                    items.append(
                        self._apply_tied_leaf(
                            path, g, params[i], canon_st, ctx, flat_g, updated_canon
                        )
                    )
                else:
                    items.append(
                        self._walk_apply(g, params[i], state[i], path, ctx, flat_g, updated_canon)
                    )
            return type(grads)(items)
        return self._apply_leaf(prefix or "_single", grads, params, state, ctx)

    def _lookup_state_by_path(self, path: str, fallback: Any) -> Any:
        cur: Any = self._state
        for seg in path.split("."):
            if isinstance(cur, dict) and seg in cur:
                cur = cur[seg]
            elif isinstance(cur, (list, tuple)) and seg.isdigit() and int(seg) < len(cur):
                cur = cur[int(seg)]
            else:
                return fallback
        return cur if isinstance(cur, dict) else fallback

    def apply_gradients(
        self, gradients: dict[str, Any], parameters: dict[str, Any]
    ) -> dict[str, Any]:
        """Build full-model lazy update graph with zero internal mx.eval calls."""
        mx = _import_mx()
        if not self._initialized:
            self.init(parameters)
        for name, scheduler in self._schedulers.items():
            self.state[name] = scheduler(self.step)
        self.state["step"] = self.step + mx.array(1, dtype=mx.uint64)
        ctx = _build_graph_step_ctx(self.step, self.learning_rate, self.config, mx)
        flat_g = dict(_flatten_param_leaves(gradients))
        return self._walk_apply(gradients, parameters, self.state, "", ctx, flat_g, {})
