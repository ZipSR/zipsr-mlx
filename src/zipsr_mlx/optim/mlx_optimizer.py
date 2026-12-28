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
"""Pure-functional mlx.optimizers.Optimizer adapter for full-graph mx.compile."""

from __future__ import annotations

import importlib
import weakref
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

from ..core.policy import FP32IslandFn, ZipSRConfig
from ..kernels.metal_dispatch import build_adamw_dims_seed_flags
from ._compiled_trainer import build_compiled_trainer, step_layer_group_impl
from ._emb_lazy_ops import (
    LazyEmbCoastSchedule,
    apply_lazy_embedding_gradients_impl,
    flush_lazy_rows_impl,
)
from ._emb_rowv_ops import (
    _eval_scheduler,
    build_fallback_optimizer_base,
    collect_emb_rowv_state,
    export_mlx_optimizer_state_dict,
    import_mlx_optimizer_state_dict,
)
from ._layerwise_trainer import build_layerwise_compiled_trainer
from ._mlx_graph import (
    GraphStepContext,
    KeyPath,
    build_graph_step_ctx,
    build_update_tree,
    ensure_state_skeleton,
    flatten_key_paths,
    has_restored_state,
    is_leaf_array,
    walk_buckets_counts,
)
from ._mlx_leaf_runner import (
    alias_strs,
    allocate_leaf_state,
    apply_leaf_with_meta,
    build_restored_meta,
    cache_trunk_dims,
    classify_leaf,
    compute_updated_canon,
    init_leaf_state,
    launch_trunk_graph,
)
from ._shared import emit_fp16_warning, group_tied_params, import_mx

LrOrSchedule = float | Callable[[Any], Any]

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
        _OptimizerBase = build_fallback_optimizer_base(import_mx)


def _try_load_cpp_extension() -> Any | None:
    try:
        loader = importlib.import_module("zipsr_mlx.kernels._ext_loader")
        fn = getattr(loader, "try_load_cpp_extension", None)
        if callable(fn):
            return fn(strict=False, required_symbols=("zipsr_inplace_step",))
    except ImportError:
        pass
    try:
        mod = importlib.import_module("zipsr_mlx_ext")
    except (ImportError, OSError):
        return None
    return mod if callable(getattr(mod, "zipsr_inplace_step", None)) else None


class ZipSRAdamWMLX(_OptimizerBase):
    """Pure-functional ``mlx.optimizers.Optimizer`` for full-graph ``mx.compile`` training."""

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
        emb_state_mode: str = "fp32",
        emb_rowv_min_vocab: int = 32000,
        use_batch_primitive: bool = False,
    ) -> None:
        self._leaf_meta: dict[KeyPath, dict[str, Any]] = {}
        self._dims_cache: dict[tuple[str, int], Any] = {}
        self._tied_canonical: dict[KeyPath, list[KeyPath]] = {}
        self._alias_to_canonical: dict[KeyPath, KeyPath] = {}
        self._tied_ready = False
        self._warned_fp16 = False
        self._single_leaf_ids: dict[int, str] = {}
        self._lazy_schedules: dict[KeyPath, LazyEmbCoastSchedule] = {}
        self._bound_model_ref: Any | None = None
        super().__init__()
        base_lr = 0.0 if callable(learning_rate) else float(learning_rate)
        self.config = ZipSRConfig(
            learning_rate=base_lr, beta1=float(betas[0]), beta2=float(betas[1]),
            eps=float(eps), weight_decay=float(weight_decay), use_cautious=bool(use_cautious),
            m_nf4_sr=bool(m_nf4_sr), n_rounds=int(n_rounds), seed=int(seed),
            cautious_max_scale=cautious_max_scale, emb_state_mode=emb_state_mode,
            emb_rowv_min_vocab=emb_rowv_min_vocab,
        )  # fmt: skip
        self._fp32_island_fn = fp32_island_fn
        self._fp32_island_cautious = bool(fp32_island_cautious)
        self._use_batch_primitive = bool(use_batch_primitive)
        self._ext = _try_load_cpp_extension() if use_cpp_extension else None
        self.base_weights_sha256: str | None = None
        self._maybe_schedule("learning_rate", learning_rate)

    @property
    def state(self) -> dict[str, Any]:
        return self._state

    @state.setter
    def state(self, state: dict[str, Any]) -> None:
        _OptimizerBase.state.fset(self, state)  # type: ignore[attr-defined]
        self._leaf_meta.clear()
        self._dims_cache.clear()
        self._tied_canonical.clear()
        self._alias_to_canonical.clear()
        self._tied_ready = False

    def _maybe_schedule(self, name: str, param: Any) -> None:
        mx = import_mx()
        if callable(param):
            self._schedulers[name] = param
            self._state[name] = _eval_scheduler(param, self.step, mx)
        else:
            self._state[name] = mx.array(param)

    @property
    def emb_rowv_state(self) -> dict[str, tuple[Any, Any, Any]]:
        """Return Mode A emb_rowv leaf tuples on demand (zero duplicate retained refs)."""
        return collect_emb_rowv_state(self._state)

    @property
    def using_cpp_extension(self) -> bool:
        """Return True when the compiled C++ zero-CoW Primitive extension is active."""
        return self._ext is not None

    def memory_summary(self) -> dict[str, int]:
        """Return exact 6-key tensor/param counts across trunk, FP32 islands, and emb_rowv."""
        acc = {
            "zipsr_tensors": 0, "zipsr_params": 0,
            "fp32_island_tensors": 0, "fp32_island_params": 0,
            "emb_rowv_tensors": 0, "emb_rowv_params": 0,
        }  # fmt: skip
        walk_buckets_counts(self._state, acc)
        return acc

    def _bind_model_weakref(self, model: Any) -> None:
        self._bound_model_ref = weakref.ref(model)

    def flush_lazy_rows(self, model: Any | None = None) -> int:
        """Idempotently flush all sleeping Mode B lazy_row_v_int8_m rows to current step."""
        target = (
            model
            if model is not None
            else (self._bound_model_ref() if self._bound_model_ref else None)
        )
        return 0 if target is None else flush_lazy_rows_impl(self, target)

    def apply_lazy_embedding_gradients(
        self,
        model: Any,
        param_path: str | KeyPath,
        token_ids: Any,
        grad_rows: Any,
        *,
        lr: float | None = None,
        force_grid_mode: int = 0,
    ) -> Any:
        """Apply sparse Mode B lazy_row_v_int8_m update (fail-closed on tied/OOB)."""
        return apply_lazy_embedding_gradients_impl(
            self, model, param_path, token_ids, grad_rows, lr=lr, force_grid_mode=force_grid_mode
        )

    def make_compiled_trainer(
        self,
        model: Any,
        loss_fn: Callable[..., Any],
        *,
        max_grad_norm: float | None = None,
        grad_scale: float | None = None,
        split_stages: bool | Literal["auto"] = "auto",
        compile_fwd_bwd: bool = True,
        compile_opt_step: bool = True,
    ) -> Callable[..., tuple[Any, dict[str, Any]]]:
        """Build compiled trainer (auto single-graph when unclipped, two-stage P1a otherwise)."""
        return build_compiled_trainer(
            self, model, loss_fn, max_grad_norm=max_grad_norm, grad_scale=grad_scale,
            split_stages=split_stages, compile_fwd_bwd=compile_fwd_bwd,
            compile_opt_step=compile_opt_step,
        )  # fmt: skip

    def make_layerwise_compiled_trainer(
        self,
        model: Any,
        *,
        experimental_p1b: bool = False,
        tie: bool | None = None,
        use_chunked_ce: bool = True,
        compile_layers: bool = False,
        async_eval_opt: bool = False,
        max_grad_norm: float | None = None,
        grad_accum: int = 1,
        chunk_tokens: int = 128,
        vocab_tile: int = 32768,
        verify_donation: bool = False,
    ) -> Callable[..., tuple[float, dict[str, Any]]]:
        """Build opt-in experimental layerwise trainer (P1a remains default)."""
        return build_layerwise_compiled_trainer(
            self, model, experimental_p1b=experimental_p1b, tie=tie,
            use_chunked_ce=use_chunked_ce, compile_layers=compile_layers,
            async_eval_opt=async_eval_opt, max_grad_norm=max_grad_norm, grad_accum=grad_accum,
            chunk_tokens=chunk_tokens, vocab_tile=vocab_tile, verify_donation=verify_donation,
        )  # fmt: skip

    def step_layer_group(
        self,
        layer_params: dict[str, Any],
        layer_grads: dict[str, Any],
        *,
        lr: Any,
        step: Any,
        max_rms: float | None = None,
    ) -> dict[str, Any]:
        """Minimal pluggable per-layer in-place donation hook for layerwise backward updates."""
        return step_layer_group_impl(
            self, layer_params, layer_grads, lr=lr, step=step, max_rms=max_rms
        )

    def state_dict(self, *, base_weights_sha256: str | None = None) -> dict[str, Any]:
        """Export Schema v1/v2 pure-JSON metadata and flat tensor dict (auto-flushes Mode B)."""
        if self.config.emb_state_mode == "lazy_row_v_int8_m" and self._lazy_schedules:
            self.flush_lazy_rows()
        return export_mlx_optimizer_state_dict(
            self, import_mx(), base_weights_sha256=base_weights_sha256
        )

    def load_state_dict(self, state: dict[str, Any], *, strict_config: bool = True) -> None:
        """Validate and atomically restore Schema v1/v2 optimizer state (fail-closed)."""
        import_mlx_optimizer_state_dict(self, state, import_mx(), strict_config=strict_config)

    def _alias_strs(self, kp: KeyPath) -> list[str]:
        return alias_strs(self, kp)

    def _classify_leaf(self, kp: KeyPath, parameter: Any, mx: Any) -> dict[str, Any]:
        return classify_leaf(self, kp, parameter, mx)

    def _allocate_leaf_state(
        self, meta: dict[str, Any], parameter: Any, state: dict[str, Any], mx: Any
    ) -> None:
        allocate_leaf_state(self, meta, parameter, state, mx)

    def _build_restored_meta(
        self, kp: KeyPath, parameter: Any, state: dict[str, Any]
    ) -> dict[str, Any]:
        return build_restored_meta(self, kp, parameter, state)

    def _cache_trunk_dims(self, path_s: str, meta: dict[str, Any], parameter: Any, mx: Any) -> None:
        cache_trunk_dims(self, path_s, meta, parameter, mx)

    def _init_leaf_state(
        self, kp: KeyPath, parameter: Any, state: dict[str, Any], mx: Any
    ) -> dict[str, Any]:
        return init_leaf_state(self, kp, parameter, state, mx)

    def init_single(self, parameter: Any, state: dict[str, Any]) -> None:
        """Initialize single-leaf optimizer state lazily without mutating restored state."""
        if parameter is None or has_restored_state(state):
            return
        label = self._single_leaf_ids.setdefault(id(state), f"_single_{len(self._single_leaf_ids)}")
        mx = import_mx()
        self._allocate_leaf_state(
            self._classify_leaf((label,), parameter, mx), parameter, state, mx
        )

    def _rebuild_tied_maps(self, parameters: Any) -> None:
        self._tied_canonical.clear()
        self._alias_to_canonical.clear()
        for paths, _param in group_tied_params(flatten_key_paths(parameters)):
            canon = paths[0]
            self._tied_canonical[canon] = paths
            for kp in paths:
                self._alias_to_canonical[kp] = canon
        self._tied_ready = True

    def _walk_init(self, params: Any, state: Any, prefix: KeyPath, mx: Any) -> None:
        pairs = params.items() if isinstance(params, dict) else enumerate(params)
        for k, v in pairs:
            if v is None or (not isinstance(v, (dict, list, tuple)) and not is_leaf_array(v)):
                continue
            kp = (*prefix, k)
            if is_leaf_array(v):
                if isinstance(state[k], dict):
                    self._init_leaf_state(kp, v, state[k], mx)
            else:
                self._walk_init(v, state[k], kp, mx)

    def init(self, parameters: dict[str, Any]) -> None:
        """Initialize optimizer state tree matching ``parameters`` with tied-param dedup."""
        mx = import_mx()
        ensure_state_skeleton(parameters, self._state)
        self._rebuild_tied_maps(parameters)
        self._walk_init(parameters, self._state, (), mx)
        self._initialized = True

    def _get_trunk_dims(self, path_s: str, numel: int, mx: Any, seed: int) -> Any:
        dims_key = (path_s, numel)
        dims_arr = self._dims_cache.get(dims_key)
        if dims_arr is None:
            dims_arr = build_adamw_dims_seed_flags(numel, seed, self.config, mx)
            self._dims_cache[dims_key] = dims_arr
        return dims_arr

    def _launch_trunk_graph(
        self, path_s: str, g: Any, p: Any, st: dict[str, Any], fp_arr: Any, ctx: GraphStepContext, seed: int
    ) -> Any:  # fmt: skip
        return launch_trunk_graph(self, path_s, g, p, st, fp_arr, ctx, seed)

    def _apply_leaf_with_meta(
        self, path_s: str, g: Any, p: Any, st: dict[str, Any], meta: dict[str, Any], ctx: GraphStepContext
    ) -> Any:  # fmt: skip
        return apply_leaf_with_meta(self, path_s, g, p, st, meta, ctx)

    def apply_single(self, gradient: Any, parameter: Any, state: dict[str, Any]) -> Any:
        """Apply one lazy graph update to a single parameter leaf (unique seed, step++)."""
        mx = import_mx()
        self.state["step"] = self.step + mx.array(1, dtype=getattr(mx, "uint64", mx.uint32))
        ctx = build_graph_step_ctx(self.step, self.learning_rate, self.config, mx)
        label = self._single_leaf_ids.setdefault(id(state), f"_single_{len(self._single_leaf_ids)}")
        kp: KeyPath = (label,)
        if has_restored_state(state):
            meta = self._build_restored_meta(kp, parameter, state)
        else:
            meta = self._classify_leaf(kp, parameter, mx)
            self._allocate_leaf_state(meta, parameter, state, mx)
        res = self._apply_leaf_with_meta(label, gradient, parameter, state, meta, ctx)
        if ctx.fp16_paths and not self._warned_fp16:
            self._warned_fp16 = True
            emit_fp16_warning(ctx.fp16_paths, owner="ZipSRAdamWMLX")
        return res

    def _compute_updated_canon(
        self, parameters: Any, flat_g: dict[KeyPath, Any], ctx: GraphStepContext
    ) -> dict[KeyPath, Any]:
        return compute_updated_canon(self, parameters, flat_g, ctx)

    def _apply_gradients_with_arrays(
        self, gradients: dict[str, Any], parameters: dict[str, Any], lr_arr: Any, step_arr: Any
    ) -> dict[str, Any]:
        """Build update graph with pre-materialized 0-D mx.array lr and step (zero .item())."""
        mx = import_mx()
        self.state["learning_rate"] = lr_arr
        self.state["step"] = step_arr
        ctx = build_graph_step_ctx(step_arr, lr_arr, self.config, mx)
        updated = self._compute_updated_canon(parameters, dict(flatten_key_paths(gradients)), ctx)
        if ctx.fp16_paths and not self._warned_fp16:
            self._warned_fp16 = True
            emit_fp16_warning(ctx.fp16_paths, owner="ZipSRAdamWMLX")
        return build_update_tree(parameters, (), self._alias_to_canonical, updated)

    def apply_gradients(
        self, gradients: dict[str, Any], parameters: dict[str, Any]
    ) -> dict[str, Any]:
        """Build full-model lazy update graph with zero internal mx.eval calls."""
        mx = import_mx()
        if not self._initialized:
            self.init(parameters)
        elif not self._tied_ready:
            self._rebuild_tied_maps(parameters)
        for name, scheduler in self._schedulers.items():
            self.state[name] = _eval_scheduler(scheduler, self.step, mx)
        next_step = self.step + mx.array(1, dtype=getattr(mx, "uint64", mx.uint32))
        return self._apply_gradients_with_arrays(
            gradients, parameters, self.learning_rate, next_step
        )
