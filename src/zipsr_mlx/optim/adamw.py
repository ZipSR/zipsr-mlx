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
"""Hybrid ZipSR-AdamW optimizer for custom Apple Silicon MLX / mlx-lm training loops."""

from __future__ import annotations

import dataclasses
import warnings
from typing import Any, Callable, Union

from ..core.policy import (
    FP32IslandFn,
    StepScalars,
    ZipSRConfig,
    compute_step_scalars,
    is_fp32_island,
    is_no_decay_param,
)
from ..kernels.metal_dispatch import (
    build_adamw_dims_seed_flags,
    build_adamw_fparams,
    build_adamw_step_u,
    launch_adamw_block128,
)
from .checkpoint import export_state_dict, import_state_dict

LrOrSchedule = Union[float, Callable[[int], float]]

_FP32_STEP_CACHE: dict[tuple[int, str, bool], Any] = {}
_FP32_SPLIT_STEP_CACHE: dict[tuple[int, str], tuple[Any, Any, Any, Any]] = {}
_SMALL_ISLAND_MAX_NUMEL = 1_000_000


def _import_mlx_utils() -> tuple[Any, Any, Any]:
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten

    return mx, tree_flatten, tree_unflatten


def _fnv1a_64(text: str) -> int:
    h = 0xCBF29CE484222325
    for byte in text.encode("utf-8"):
        h ^= byte
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def _stable_param_seed(base_seed: int, name: str) -> int:
    return (int(base_seed) ^ _fnv1a_64(name)) & 0xFFFFFFFFFFFFFFFF


def _as_f32_scalar(val: float, mx: Any) -> Any:
    arr_fn = getattr(mx, "array", None)
    return arr_fn(val, dtype=mx.float32) if callable(arr_fn) else val


def _make_fp32_scalar_tuples(sc: StepScalars, mx: Any) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    base = (
        _as_f32_scalar(sc.beta1, mx),
        _as_f32_scalar(sc.one_m_beta1, mx),
        _as_f32_scalar(sc.beta2, mx),
        _as_f32_scalar(sc.one_m_beta2, mx),
        _as_f32_scalar(sc.inv_bc1, mx),
        _as_f32_scalar(sc.inv_sqrt_bc2, mx),
        _as_f32_scalar(sc.eps, mx),
        _as_f32_scalar(sc.lr, mx),
    )
    return (*base, _as_f32_scalar(sc.lr_wd_host, mx)), (*base, _as_f32_scalar(0.0, mx))


def _get_compiled_fp32_step(mx: Any, out_dtype: Any, *, shapeless: bool = True) -> Any:
    key = (id(mx), str(out_dtype), bool(shapeless))
    fn = _FP32_STEP_CACHE.get(key)
    if fn is not None:
        return fn

    def _core(w32, m32, v32, g, b1, omb1, b2, omb2, ibc1, isbc2, eps, lr, lr_wd):
        g32 = g.astype(mx.float32)
        m_new = b1 * m32 + omb1 * g32
        v_new = b2 * v32 + omb2 * (g32 * g32)
        w_new = w32 - lr_wd * w32 - lr * (m_new * ibc1) / (mx.sqrt(v_new) * isbc2 + eps)
        return w_new, m_new, v_new, w_new.astype(out_dtype)

    compile_fn = getattr(mx, "compile", None)
    fn = compile_fn(_core, shapeless=shapeless) if callable(compile_fn) else _core
    _FP32_STEP_CACHE[key] = fn
    return fn


def _get_compiled_fp32_split_steps(mx: Any, out_dtype: Any) -> tuple[Any, Any, Any, Any]:
    key = (id(mx), str(out_dtype))
    cached = _FP32_SPLIT_STEP_CACHE.get(key)
    if cached is not None:
        return cached

    def _c_m(m32, g, b1, omb1):
        return b1 * m32 + omb1 * g.astype(mx.float32)

    def _c_v(v32, g, b2, omb2):
        g32 = g.astype(mx.float32)
        return b2 * v32 + omb2 * (g32 * g32)

    def _c_w(w32, m_new, v_new, ibc1, isbc2, eps, lr, lr_wd):
        return w32 - lr_wd * w32 - lr * (m_new * ibc1) / (mx.sqrt(v_new) * isbc2 + eps)

    def _c_p(w_new):
        return w_new.astype(out_dtype)

    compile_fn = getattr(mx, "compile", None)
    raw = (_c_m, _c_v, _c_w, _c_p)
    steps: Any = tuple(compile_fn(f, shapeless=False) for f in raw) if callable(compile_fn) else raw
    _FP32_SPLIT_STEP_CACHE[key] = steps
    return steps


def _run_fp32_split_step(
    bufs: list[Any],
    scalar_tuple: tuple[Any, ...],
    mx: Any,
    out_dtype: Any,
) -> tuple[Any, Any, Any, Any]:
    steps = _get_compiled_fp32_split_steps(mx, out_dtype)
    m32_new = steps[0](bufs[1], bufs[3], *scalar_tuple[:2])
    bufs[1] = None
    v32_new = steps[1](bufs[2], bufs[3], *scalar_tuple[2:4])
    bufs[2] = None
    bufs[3] = None
    w32_new = steps[2](bufs[0], m32_new, v32_new, *scalar_tuple[4:])
    bufs[0] = None
    return w32_new, m32_new, v32_new, steps[3](w32_new)


def _group_tied_params(
    flat_p: list[tuple[str, Any]],
) -> list[tuple[list[str], Any]]:
    by_id: dict[int, tuple[list[str], Any]] = {}
    for name, param in flat_p:
        pid = id(param)
        if pid in by_id:
            by_id[pid][0].append(name)
        else:
            by_id[pid] = ([name], param)
    return list(by_id.values())


def _sum_tied_grads(paths: list[str], flat_g: dict[str, Any], mx: Any) -> Any | None:
    acc: Any | None = None
    promoted = False
    for path in paths:
        g = flat_g.pop(path, None)
        if g is None:
            continue
        if acc is None:
            acc = g
            continue
        if not promoted:
            acc = acc.astype(mx.float32)
            promoted = True
        acc = acc + g.astype(mx.float32)
    return acc


def _clear_grad_dict(node: dict[Any, Any], path: str) -> bool:
    if path in node:
        del node[path]
        return True
    dot = path.find(".")
    while dot >= 0:
        head = path[:dot]
        if head in node and _clear_grad_path(node[head], path[dot + 1 :]):
            return True
        dot = path.find(".", dot + 1)
    return False


def _clear_grad_path(node: Any, path: str) -> bool:
    if isinstance(node, dict):
        return _clear_grad_dict(node, path)
    if not isinstance(node, list):
        return False
    head, sep, tail = path.partition(".")
    if not head.isdigit():
        return False
    idx = int(head)
    if idx < 0 or idx >= len(node):
        return False
    if not sep:
        node[idx] = None
        return True
    return _clear_grad_path(node[idx], tail)


def _clear_group_grads(paths: list[str], grads: Any) -> None:
    for path in paths:
        _clear_grad_path(grads, path)


def _group_no_decay(paths: list[str], shape: tuple[int, ...]) -> bool:
    return any(is_no_decay_param(p_path, shape) for p_path in paths)


def _append_updates(updates: list[tuple[str, Any]], paths: list[str], val: Any) -> None:
    for path in paths:
        updates.append((path, val))


def _pop_chunk_with_grads(
    groups: list[tuple[list[str], Any]],
    limit: int,
    flat_g: dict[str, Any],
    mx: Any,
) -> list[tuple[list[str], Any, Any]]:
    batch: list[tuple[list[str], Any, Any]] = []
    while groups and len(batch) < limit:
        paths, param = groups.pop(0)
        grad = _sum_tied_grads(paths, flat_g, mx)
        if grad is not None:
            batch.append((paths, param, grad))
        else:
            del param
    return batch


def _emit_fp16_warning(fp16_paths: list[str]) -> None:
    sample = ", ".join(fp16_paths[:3])
    warnings.warn(
        f"ZipSRAdamW: {len(fp16_paths)} float16 parameter(s) (e.g., {sample}) routed to "
        "FP32-state fallback instead of 4-bit BF16-SR Metal trunk; cast weights to "
        "mx.bfloat16 (e.g. model.set_dtype(mx.bfloat16)) for 4-bit state.",
        UserWarning,
        stacklevel=3,
    )


def _validate_grad_shape(name: str, p: Any, g: Any) -> None:
    if tuple(p.shape) != tuple(g.shape):
        raise ValueError(
            f"Gradient shape mismatch for {name!r}: param={tuple(p.shape)} vs grad={tuple(g.shape)}"
        )


def _validate_cached_q_state(name: str, entry: tuple[Any, ...], numel: int, mx: Any) -> None:
    if len(entry) != 4:
        raise ValueError(f"Cached q_state[{name!r}] must be a 4-tuple, got length {len(entry)}")
    specs = (
        ("mq", entry[0], numel // 2, mx.uint8),
        ("ms", entry[1], numel // 128, mx.float32),
        ("vq", entry[2], numel // 2, mx.uint8),
        ("vs", entry[3], numel // 128, mx.float32),
    )
    for label, arr, exp_size, exp_dt in specs:
        if int(getattr(arr, "size", -1)) != exp_size or getattr(arr, "dtype", None) != exp_dt:
            raise ValueError(
                f"Cached q_state[{name!r}].{label} mismatch for numel={numel}: "
                f"expected size={exp_size} dtype={exp_dt}, "
                f"got size={getattr(arr, 'size', None)} dtype={getattr(arr, 'dtype', None)}"
            )


def _validate_cached_fp32_state(
    name: str, entry: tuple[Any, ...], shape: tuple[int, ...], mx: Any
) -> None:
    if len(entry) != 3:
        raise ValueError(f"Cached fp32_state[{name!r}] must be a 3-tuple, got length {len(entry)}")
    for label, arr in zip(("w32", "m32", "v32"), entry):
        if tuple(getattr(arr, "shape", ())) != shape or getattr(arr, "dtype", None) != mx.float32:
            raise ValueError(
                f"Cached fp32_state[{name!r}].{label} mismatch: expected shape={shape} "
                f"dtype={mx.float32}, got shape={getattr(arr, 'shape', None)} "
                f"dtype={getattr(arr, 'dtype', None)}"
            )


@dataclasses.dataclass
class _StepContext:
    step_bc: int
    sc: StepScalars
    sc_nodecay: StepScalars
    fparams_decay: Any
    fparams_nodecay: Any
    step_u_pair: tuple[Any, Any]
    fp32_scalars: tuple[tuple[Any, ...], tuple[Any, ...]]
    fp16_paths: list[str]
    mx: Any
    tree_unflatten: Any


class ZipSRAdamW:
    """Masterless BF16-SR + block-128 NF4/Dyn4 AdamW with FP32 Emb32/LN32 islands.

    Designed for explicit custom MLX / ``mlx-lm`` training loops via ``step_model()``.
    Evaluates and updates trunk parameters in configurable ``eval_chunk_size`` chunks
    (default ``8``; set ``1`` for per-leaf eval), coalesces small FP32 islands
    (``< 1M`` elements), and updates giant FP32 islands (``>= 1M``, e.g. embeddings)
    individually with compiled in-place FP32 buffer donation. Pass
    ``consume_grads=True`` to ``step_model()`` to release trunk gradients before
    large FP32 islands and allow gradient buffer donation into the updated weight.
    Isolated 2D trunk benchmarks stay near ``peak/active ~= 1.01x``; end-to-end
    ``mlx-lm`` peak memory additionally reflects activations, live gradients, and
    FP32 island working memory.

    ``cautious_max_scale`` defaults to ``None`` (0-bit v0.1.0 parity); pass ``4.0``
    (exact ``2^-2``, healthy ``p=0.50`` clip rate ``2.08e-9``; ``8.0`` optional; avoid
    ``2.0``) for sparse/RL/noisy fine-tuning. ``m_nf4_sr`` defaults to ``False``.

    Note: ``v0.1.x`` does not inherit from ``mlx.optimizers.Optimizer`` and cannot be
    passed directly into ``mlx_lm.tuner.trainer.train()``. LR callables follow MLX's
    ``0``-based step convention.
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
        eval_chunk_size: int = 8,
    ) -> None:
        if (
            isinstance(eval_chunk_size, bool)
            or not isinstance(eval_chunk_size, int)
            or eval_chunk_size < 1
        ):
            raise ValueError(f"eval_chunk_size must be an int >= 1, got {eval_chunk_size!r}")
        self._lr_source = learning_rate
        base_lr = 0.0 if callable(learning_rate) else float(learning_rate)
        self._last_lr = base_lr
        self._fp32_island_fn = fp32_island_fn
        self._warned_fp16 = False
        self.eval_chunk_size = eval_chunk_size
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
        self.step_num = 0
        self.q_state: dict[str, tuple[Any, Any, Any, Any]] = {}
        self.fp32_state: dict[str, tuple[Any, Any, Any]] = {}
        self.zipsr_tensors = 0
        self.fp32_tensors = 0
        self.zipsr_params = 0
        self.fp32_params = 0
        self._static_param_cache: dict[tuple[str, int, int], Any] = {}

    @property
    def learning_rate(self) -> float:
        """Return the most recently resolved learning rate (or base float)."""
        return self._last_lr

    def _current_lr(self, step0: int) -> float:
        if callable(self._lr_source):
            return float(self._lr_source(step0))
        return float(self._lr_source)

    def _get_dims_seed_flags(self, name: str, numel: int, mx: Any) -> Any:
        cache_key = (name, numel, id(mx))
        cached = self._static_param_cache.get(cache_key)
        if cached is None:
            seed = _stable_param_seed(self.config.seed, name)
            cached = build_adamw_dims_seed_flags(numel, seed, self.config, mx)
            self._static_param_cache[cache_key] = cached
        return cached

    def _validate_zipsr_leaf(self, name: str, p: Any, g: Any, mx: Any) -> int:
        _validate_grad_shape(name, p, g)
        numel = int(p.size)
        if numel <= 0 or (numel % 128) != 0:
            raise ValueError(f"Param {name!r} requires positive numel % 128 == 0, got {numel}")
        if name in self.q_state:
            _validate_cached_q_state(name, self.q_state[name], numel, mx)
        return numel

    def _launch_zipsr_leaf(
        self,
        name: str,
        p: Any,
        g: Any,
        step_bc: int,
        scalars: StepScalars,
        mx: Any,
        *,
        fparams: Any | None = None,
        step_u: Any | None = None,
    ) -> tuple[Any, tuple[Any, Any, Any, Any]]:
        numel = int(p.size)
        is_first = name not in self.q_state
        seed = _stable_param_seed(self.config.seed, name)
        out = launch_adamw_block128(
            p.reshape((-1,)).view(mx.uint16),
            g.reshape((-1,)),
            self._acquire_q_state(name, numel, mx),
            numel=numel,
            scalars=scalars,
            seed=seed,
            step=step_bc,
            is_first=is_first,
            cfg=self.config,
            fparams=fparams,
            dims_seed_flags=self._get_dims_seed_flags(name, numel, mx),
            step_u=step_u,
        )
        p_new = out[0].view(mx.bfloat16).reshape(p.shape)
        return p_new, (out[1], out[2], out[3], out[4])

    def _step_zipsr_param(
        self,
        name: str,
        p: Any,
        g: Any,
        step_bc: int,
        scalars: StepScalars,
        fparams: Any | None = None,
        step_u: Any | None = None,
    ) -> Any:
        mx, _, _ = _import_mlx_utils()
        self._validate_zipsr_leaf(name, p, g, mx)
        p_new, q_st = self._launch_zipsr_leaf(
            name, p, g, step_bc, scalars, mx, fparams=fparams, step_u=step_u
        )
        mx.eval(p_new, *q_st)
        self.q_state[name] = q_st
        return p_new

    def _acquire_q_state(self, name: str, numel: int, mx: Any) -> tuple[Any, Any, Any, Any]:
        if name in self.q_state:
            return self.q_state.pop(name)
        nb = numel // 128
        self.zipsr_tensors += 1
        self.zipsr_params += numel
        return (
            mx.zeros((numel // 2,), dtype=mx.uint8),
            mx.zeros((nb,), dtype=mx.float32),
            mx.zeros((numel // 2,), dtype=mx.uint8),
            mx.zeros((nb,), dtype=mx.float32),
        )

    def _validate_fp32_leaf(self, name: str, p: Any, g: Any, mx: Any) -> None:
        _validate_grad_shape(name, p, g)
        if name in self.fp32_state:
            _validate_cached_fp32_state(name, self.fp32_state[name], tuple(p.shape), mx)

    def _pop_fp32_state(self, name: str, p: Any, mx: Any) -> list[Any]:
        if name in self.fp32_state:
            return list(self.fp32_state.pop(name))
        self.fp32_tensors += 1
        self.fp32_params += int(p.size)
        w32 = p.astype(mx.float32)
        return [w32, mx.zeros_like(w32), mx.zeros_like(w32)]

    def _launch_fp32_leaf(
        self, name: str, p: Any, g: Any, scalar_tuple: tuple[Any, ...], mx: Any
    ) -> tuple[Any, Any, Any, Any]:
        spec = (int(p.size) >= _SMALL_ISLAND_MAX_NUMEL, p.dtype)
        bufs = self._pop_fp32_state(name, p, mx)
        del p
        bufs.append(g)
        del g
        if spec[0]:
            return _run_fp32_split_step(bufs, scalar_tuple, mx, spec[1])
        return _get_compiled_fp32_step(mx, spec[1], shapeless=True)(
            bufs[0], bufs[1], bufs[2], bufs[3], *scalar_tuple
        )

    def _step_fp32_param(
        self, name: str, p: Any, g: Any, scalar_tuple: tuple[Any, ...], mx: Any
    ) -> Any:
        self._validate_fp32_leaf(name, p, g, mx)
        w32_new, m32_new, v32_new, p_new = self._launch_fp32_leaf(name, p, g, scalar_tuple, mx)
        del p, g
        mx.eval(w32_new, m32_new, v32_new, p_new)
        self.fp32_state[name] = (w32_new, m32_new, v32_new)
        return p_new

    def _is_group_island(self, paths: list[str], p: Any, mx: Any) -> bool:
        shape = tuple(p.shape)
        if p.dtype != mx.bfloat16:
            return True
        return any(
            is_fp32_island(
                p_path,
                shape,
                block_size=self.config.block_size,
                fp32_island_fn=self._fp32_island_fn,
            )
            for p_path in paths
        )

    def _record_fp16_if_fallback(self, paths: list[str], p: Any, ctx: _StepContext) -> None:
        fp16_dt = getattr(ctx.mx, "float16", None)
        if fp16_dt is None or p.dtype != fp16_dt:
            return
        shape = tuple(p.shape)
        in_island = any(
            is_fp32_island(
                p_path,
                shape,
                block_size=self.config.block_size,
                fp32_island_fn=self._fp32_island_fn,
            )
            for p_path in paths
        )
        if not in_island:
            ctx.fp16_paths.append(paths[0])

    def _update_single(self, paths: list[str], p: Any, g: Any, ctx: _StepContext) -> Any:
        key, shape = paths[0], tuple(p.shape)
        no_decay = any(is_no_decay_param(p_path, shape) for p_path in paths)
        self._record_fp16_if_fallback(paths, p, ctx)
        if self._is_group_island(paths, p, ctx.mx):
            scalars_t = ctx.fp32_scalars[1] if no_decay else ctx.fp32_scalars[0]
            return self._step_fp32_param(key, p, g, scalars_t, ctx.mx)
        sc = ctx.sc_nodecay if no_decay else ctx.sc
        fp_arr = ctx.fparams_nodecay if no_decay else ctx.fparams_decay
        step_u = ctx.step_u_pair[1 if key not in self.q_state else 0]
        return self._step_zipsr_param(key, p, g, ctx.step_bc, sc, fparams=fp_arr, step_u=step_u)

    def _update_group(
        self, model: Any, paths: list[str], param: Any, grad: Any, ctx: _StepContext
    ) -> None:
        p_new = self._update_single(paths, param, grad, ctx)
        model.update(ctx.tree_unflatten([(path, p_new) for path in paths]))
        del param, grad, p_new

    def _split_groups(
        self, groups: list[tuple[list[str], Any]], mx: Any
    ) -> tuple[
        list[tuple[list[str], Any]],
        list[tuple[list[str], Any]],
        list[tuple[list[str], Any]],
    ]:
        trunk_g: list[tuple[list[str], Any]] = []
        small_g: list[tuple[list[str], Any]] = []
        giant_g: list[tuple[list[str], Any]] = []
        for paths, param in groups:
            if not self._is_group_island(paths, param, mx):
                trunk_g.append((paths, param))
            elif int(param.size) < _SMALL_ISLAND_MAX_NUMEL:
                small_g.append((paths, param))
            else:
                giant_g.append((paths, param))
        small_g.sort(key=lambda item: int(item[1].size))
        giant_g.sort(key=lambda item: int(item[1].size))
        return trunk_g, small_g, giant_g

    def _partition_groups(
        self, groups: list[tuple[list[str], Any]], mx: Any
    ) -> list[tuple[list[str], Any]]:
        trunk_g, small_g, giant_g = self._split_groups(groups, mx)
        return trunk_g + small_g + giant_g

    def _run_trunk_chunk(
        self,
        model: Any,
        batch: list[tuple[list[str], Any, Any]],
        grads: Any,
        consume_grads: bool,
        ctx: _StepContext,
    ) -> None:
        for paths, param, grad in batch:
            self._validate_zipsr_leaf(paths[0], param, grad, ctx.mx)
        eval_bufs: list[Any] = []
        new_states: list[tuple[str, tuple[Any, Any, Any, Any]]] = []
        updates: list[tuple[str, Any]] = []
        while batch:
            paths, param, grad = batch.pop(0)
            if consume_grads:
                _clear_group_grads(paths, grads)
            no_decay = _group_no_decay(paths, tuple(param.shape))
            p_new, q_st = self._launch_zipsr_leaf(
                paths[0],
                param,
                grad,
                ctx.step_bc,
                ctx.sc_nodecay if no_decay else ctx.sc,
                ctx.mx,
                fparams=ctx.fparams_nodecay if no_decay else ctx.fparams_decay,
                step_u=ctx.step_u_pair[1 if paths[0] not in self.q_state else 0],
            )
            eval_bufs.extend((p_new, *q_st))
            new_states.append((paths[0], q_st))
            _append_updates(updates, paths, p_new)
            del param, grad, p_new, q_st
        ctx.mx.eval(*eval_bufs)
        self.q_state.update(new_states)
        model.update(ctx.tree_unflatten(updates))
        del eval_bufs, new_states, updates

    def _run_island_chunk(
        self,
        model: Any,
        batch: list[tuple[list[str], Any, Any]],
        grads: Any,
        consume_grads: bool,
        ctx: _StepContext,
    ) -> None:
        for paths, param, grad in batch:
            self._validate_fp32_leaf(paths[0], param, grad, ctx.mx)
        eval_bufs: list[Any] = []
        new_states: list[tuple[str, tuple[Any, Any, Any]]] = []
        updates: list[tuple[str, Any]] = []
        while batch:
            paths, param, grad = batch.pop(0)
            self._record_fp16_if_fallback(paths, param, ctx)
            if consume_grads:
                _clear_group_grads(paths, grads)
            sc_t = ctx.fp32_scalars[1 if _group_no_decay(paths, tuple(param.shape)) else 0]
            out = self._launch_fp32_leaf(paths[0], param, grad, sc_t, ctx.mx)
            eval_bufs.extend(out)
            new_states.append((paths[0], (out[0], out[1], out[2])))
            _append_updates(updates, paths, out[3])
            del param, grad, out
        ctx.mx.eval(*eval_bufs)
        self.fp32_state.update(new_states)
        model.update(ctx.tree_unflatten(updates))
        del eval_bufs, new_states, updates

    def _build_step_ctx(self, mx: Any, tree_unflatten: Any) -> _StepContext:
        step_bc = self.step_num + 1
        sc = compute_step_scalars(self.config, step_bc, lr_override=self._last_lr)
        sc_nd = compute_step_scalars(
            dataclasses.replace(self.config, weight_decay=0.0),
            step_bc,
            lr_override=self._last_lr,
        )
        return _StepContext(
            step_bc=step_bc,
            sc=sc,
            sc_nodecay=sc_nd,
            fparams_decay=build_adamw_fparams(sc, self.config, mx),
            fparams_nodecay=build_adamw_fparams(sc_nd, self.config, mx),
            step_u_pair=(
                build_adamw_step_u(step_bc, False, mx),
                build_adamw_step_u(step_bc, True, mx),
            ),
            fp32_scalars=_make_fp32_scalar_tuples(sc, mx),
            fp16_paths=[],
            mx=mx,
            tree_unflatten=tree_unflatten,
        )

    def step_model(
        self,
        model: Any,
        grads: Any,
        *,
        lr: float | None = None,
        consume_grads: bool = False,
    ) -> float:
        """Apply one optimizer step updating trunk chunks first, then small and giant FP32 islands."""
        mx, tree_flatten, tree_unflatten = _import_mlx_utils()
        self._last_lr = self._current_lr(self.step_num) if lr is None else float(lr)
        ctx = self._build_step_ctx(mx, tree_unflatten)
        flat_g = dict(tree_flatten(grads))
        trunk_g, small_g, giant_g = self._split_groups(
            _group_tied_params(list(tree_flatten(model.trainable_parameters()))), mx
        )
        while trunk_g:
            if batch := _pop_chunk_with_grads(trunk_g, self.eval_chunk_size, flat_g, mx):
                self._run_trunk_chunk(model, batch, grads, consume_grads, ctx)
        small_k = len(small_g) if self.eval_chunk_size > 1 else 1
        while small_g:
            if batch := _pop_chunk_with_grads(small_g, small_k, flat_g, mx):
                self._run_island_chunk(model, batch, grads, consume_grads, ctx)
        while giant_g:
            if batch := _pop_chunk_with_grads(giant_g, 1, flat_g, mx):
                self._run_island_chunk(model, batch, grads, consume_grads, ctx)
        if ctx.fp16_paths and not self._warned_fp16:
            self._warned_fp16 = True
            _emit_fp16_warning(ctx.fp16_paths)
        self.step_num = ctx.step_bc
        return self._last_lr

    def state_dict(self) -> dict[str, Any]:
        """Export Schema v1 pure-JSON metadata and flat MLX tensor dict (zero pickle)."""
        mx, _, _ = _import_mlx_utils()
        return export_state_dict(self, mx)

    def load_state_dict(self, state: dict[str, Any], *, strict_config: bool = True) -> None:
        """Validate and atomically restore Schema v1 optimizer state (fail-closed)."""
        mx, _, _ = _import_mlx_utils()
        import_state_dict(self, state, mx, strict_config=strict_config)

    def memory_summary(self) -> dict[str, int]:
        """Return parameter and tensor counts partitioned by 4-bit trunk vs FP32 island."""
        return {
            "zipsr_tensors": self.zipsr_tensors,
            "zipsr_params": self.zipsr_params,
            "fp32_island_tensors": self.fp32_tensors,
            "fp32_island_params": self.fp32_params,
        }
