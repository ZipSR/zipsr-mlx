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
from collections.abc import Callable
from typing import Any

from ..core.policy import (
    FP32IslandFn,
    StepScalars,
    ZipSRConfig,
    compute_cautious_min_phi,
    compute_step_scalars,
    is_cautious_exempt_param,
    is_fp32_island,
    is_no_decay_param,
)
from ..kernels.metal_dispatch import (
    build_adamw_dims_seed_flags,
    build_adamw_fparams,
    build_adamw_step_u,
    launch_adamw_block128,
)
from ._shared import (
    SMALL_ISLAND_MAX_NUMEL,
    emit_fp16_warning,
    fnv1a_64,
    get_compiled_fp32_step,
    group_tied_params,
    import_mlx_utils,
    make_fp32_scalar_tuples,
    run_fp32_split_4x1_step,
    stable_param_seed,
    sum_tied_grads,
    validate_grad_shape,
    validate_numel_bounds,
)
from .checkpoint import export_state_dict, import_state_dict

LrOrSchedule = float | Callable[[int], float]

_SMALL_ISLAND_MAX_NUMEL = SMALL_ISLAND_MAX_NUMEL
_import_mlx_utils = import_mlx_utils
_fnv1a_64 = fnv1a_64
_stable_param_seed = stable_param_seed
_group_tied_params = group_tied_params
_sum_tied_grads = sum_tied_grads
_emit_fp16_warning = emit_fp16_warning
_run_fp32_split_step = run_fp32_split_4x1_step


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


def _group_cautious_exempt(paths: list[str]) -> bool:
    return any(is_cautious_exempt_param(p_path) for p_path in paths)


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
        grad = sum_tied_grads(paths, flat_g, mx)
        if grad is not None:
            batch.append((paths, param, grad))
        else:
            del param
    return batch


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
    for label, arr in zip(("w32", "m32", "v32"), entry, strict=True):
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

    Supports explicit custom MLX / ``mlx-lm`` training loops via ``step_model()``.
    Evaluates trunk parameters in ``eval_chunk_size`` chunks (default ``8``),
    coalesces small FP32 islands (``< 1M`` elements), and splits giant FP32 islands
    (``>= 1M``) into 4x1 single-output compiled steps to avoid extra FP32 grad copies.
    """

    def __init__(
        self,
        learning_rate: LrOrSchedule = 1e-4, *,
        betas: tuple[float, float] = (0.9, 0.999), eps: float = 1e-8, weight_decay: float = 0.01,
        use_cautious: bool = True, m_nf4_sr: bool = False, n_rounds: int = 7, seed: int = 42,
        cautious_max_scale: float | None = None, fp32_island_fn: FP32IslandFn | None = None,
        eval_chunk_size: int = 8, fp32_island_cautious: bool = False,
    ) -> None:  # fmt: skip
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
        self._fp32_island_cautious = bool(fp32_island_cautious)
        self._warned_fp16 = False
        self.eval_chunk_size = eval_chunk_size
        self.config = ZipSRConfig(
            learning_rate=base_lr, beta1=float(betas[0]), beta2=float(betas[1]),
            eps=float(eps), weight_decay=float(weight_decay), use_cautious=bool(use_cautious),
            m_nf4_sr=bool(m_nf4_sr), n_rounds=int(n_rounds), seed=int(seed),
            cautious_max_scale=cautious_max_scale,
        )  # fmt: skip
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
        return (
            float(self._lr_source(step0)) if callable(self._lr_source) else float(self._lr_source)
        )

    def _get_dims_seed_flags(self, name: str, numel: int, mx: Any) -> Any:
        cache_key = (name, numel, id(mx))
        cached = self._static_param_cache.get(cache_key)
        if cached is None:
            seed = stable_param_seed(self.config.seed, name)
            cached = build_adamw_dims_seed_flags(numel, seed, self.config, mx)
            self._static_param_cache[cache_key] = cached
        return cached

    def _validate_zipsr_leaf(self, name: str, p: Any, g: Any, mx: Any) -> int:
        validate_grad_shape(name, p, g)
        numel = int(p.size)
        validate_numel_bounds(name, numel, require_block128=True)
        if name in self.q_state:
            _validate_cached_q_state(name, self.q_state[name], numel, mx)
        return numel

    def _launch_zipsr_leaf(
        self, name: str, p: Any, g: Any, step_bc: int, scalars: StepScalars, mx: Any,
        *, fparams: Any | None = None, step_u: Any | None = None,
    ) -> tuple[Any, tuple[Any, Any, Any, Any]]:  # fmt: skip
        numel = int(p.size)
        is_first = name not in self.q_state
        seed = stable_param_seed(self.config.seed, name)
        out = launch_adamw_block128(
            p.reshape((-1,)).view(mx.uint16), g.reshape((-1,)), self._acquire_q_state(name, numel, mx),
            numel=numel, scalars=scalars, seed=seed, step=step_bc, is_first=is_first,
            cfg=self.config, fparams=fparams, dims_seed_flags=self._get_dims_seed_flags(name, numel, mx),
            step_u=step_u,
        )  # fmt: skip
        return out[0].view(mx.bfloat16).reshape(p.shape), (out[1], out[2], out[3], out[4])

    def _step_zipsr_param(
        self, name: str, p: Any, g: Any, step_bc: int, scalars: StepScalars,
        fparams: Any | None = None, step_u: Any | None = None,
    ) -> Any:  # fmt: skip
        mx, _, _ = import_mlx_utils()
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
        validate_grad_shape(name, p, g)
        validate_numel_bounds(name, int(p.size))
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
        self,
        name: str,
        p: Any,
        g: Any,
        scalar_tuple: tuple[Any, ...],
        mx: Any,
        *,
        use_cautious: bool = False,
    ) -> tuple[Any, Any, Any, Any]:
        is_large = int(p.size) >= SMALL_ISLAND_MAX_NUMEL
        out_dt = p.dtype
        bufs = self._pop_fp32_state(name, p, mx)
        del p
        bufs.append(g)
        del g
        min_phi = max(0.25, compute_cautious_min_phi(self.config.cautious_max_scale, 128))
        if is_large:
            return run_fp32_split_4x1_step(
                bufs, scalar_tuple, mx, out_dt, use_cautious=use_cautious, min_phi=min_phi
            )
        fn = get_compiled_fp32_step(mx, out_dt, shapeless=True, use_cautious=use_cautious)
        if use_cautious:
            return fn(bufs[0], bufs[1], bufs[2], bufs[3], *scalar_tuple, min_phi)
        return fn(bufs[0], bufs[1], bufs[2], bufs[3], *scalar_tuple)

    def _step_fp32_param(
        self,
        name: str,
        p: Any,
        g: Any,
        scalar_tuple: tuple[Any, ...],
        mx: Any,
        *,
        use_cautious: bool = False,
    ) -> Any:
        self._validate_fp32_leaf(name, p, g, mx)
        w32_new, m32_new, v32_new, p_new = self._launch_fp32_leaf(
            name, p, g, scalar_tuple, mx, use_cautious=use_cautious
        )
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
            use_caut = (
                self._fp32_island_cautious
                and self.config.use_cautious
                and not _group_cautious_exempt(paths)
            )
            return self._step_fp32_param(key, p, g, scalars_t, ctx.mx, use_cautious=use_caut)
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

    def _split_groups(self, groups: list[tuple[list[str], Any]], mx: Any) -> tuple[Any, Any, Any]:
        trunk_g: list[tuple[list[str], Any]] = []
        small_g: list[tuple[list[str], Any]] = []
        giant_g: list[tuple[list[str], Any]] = []
        for paths, param in groups:
            if not self._is_group_island(paths, param, mx):
                trunk_g.append((paths, param))
            elif int(param.size) < SMALL_ISLAND_MAX_NUMEL:
                small_g.append((paths, param))
            else:
                giant_g.append((paths, param))
        small_g.sort(key=lambda item: int(item[1].size))
        giant_g.sort(key=lambda item: int(item[1].size))
        return trunk_g, small_g, giant_g

    def _partition_groups(self, groups: list[tuple[list[str], Any]], mx: Any) -> list[Any]:
        trunk_g, small_g, giant_g = self._split_groups(groups, mx)
        return trunk_g + small_g + giant_g

    def _run_trunk_chunk(
        self, model: Any, batch: list[Any], grads: Any, consume_grads: bool, ctx: _StepContext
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

    def _run_island_chunk(
        self, model: Any, batch: list[Any], grads: Any, consume_grads: bool, ctx: _StepContext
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
            use_caut = (
                self._fp32_island_cautious
                and self.config.use_cautious
                and not _group_cautious_exempt(paths)
            )
            out = self._launch_fp32_leaf(paths[0], param, grad, sc_t, ctx.mx, use_cautious=use_caut)
            eval_bufs.extend(out)
            new_states.append((paths[0], (out[0], out[1], out[2])))
            _append_updates(updates, paths, out[3])
            del param, grad, out
        ctx.mx.eval(*eval_bufs)
        self.fp32_state.update(new_states)
        model.update(ctx.tree_unflatten(updates))

    def _build_step_ctx(self, mx: Any, tree_unflatten: Any) -> _StepContext:
        step_bc = self.step_num + 1
        sc = compute_step_scalars(self.config, step_bc, lr_override=self._last_lr)
        sc_nd = compute_step_scalars(
            dataclasses.replace(self.config, weight_decay=0.0), step_bc, lr_override=self._last_lr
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
            fp32_scalars=make_fp32_scalar_tuples(sc, mx),
            fp16_paths=[],
            mx=mx,
            tree_unflatten=tree_unflatten,
        )

    def step_model(
        self, model: Any, grads: Any, *, lr: float | None = None, consume_grads: bool = False
    ) -> float:
        """Apply one optimizer step updating trunk chunks first, then small and giant FP32 islands."""
        mx, tree_flatten, tree_unflatten = import_mlx_utils()
        self._last_lr = self._current_lr(self.step_num) if lr is None else float(lr)
        ctx = self._build_step_ctx(mx, tree_unflatten)
        flat_g = dict(tree_flatten(grads))
        trunk_g, small_g, giant_g = self._split_groups(
            group_tied_params(list(tree_flatten(model.trainable_parameters()))), mx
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
            emit_fp16_warning(ctx.fp16_paths, owner="ZipSRAdamW")
        self.step_num = ctx.step_bc
        return self._last_lr

    def state_dict(self) -> dict[str, Any]:
        """Export Schema v1 pure-JSON metadata and flat MLX tensor dict (zero pickle)."""
        mx, _, _ = import_mlx_utils()
        return export_state_dict(self, mx)

    def load_state_dict(self, state: dict[str, Any], *, strict_config: bool = True) -> None:
        """Validate and atomically restore Schema v1 optimizer state (fail-closed)."""
        mx, _, _ = import_mlx_utils()
        import_state_dict(self, state, mx, strict_config=strict_config)

    def memory_summary(self) -> dict[str, int]:
        """Return parameter and tensor counts partitioned by 4-bit trunk vs FP32 island."""
        return {
            "zipsr_tensors": self.zipsr_tensors,
            "zipsr_params": self.zipsr_params,
            "fp32_island_tensors": self.fp32_tensors,
            "fp32_island_params": self.fp32_params,
        }
