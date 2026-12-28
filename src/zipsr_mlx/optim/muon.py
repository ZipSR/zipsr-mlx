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
"""Masterless ZipSR-Muon optimizer for Apple Silicon MLX (Polar Express, NorMuon, fused CWD)."""

from __future__ import annotations

import dataclasses
import weakref
from collections.abc import Callable
from typing import Any

import numpy as np

from ..core.arch_tokens import MUON_EXCLUDED_SEGMENTS, MUON_EXCLUDED_SUFFIXES
from ..core.constants import NS5_COEFFS
from ..core.constants import POLAR_EXPRESS_COEFFS as POLAR_EXPRESS_COEFFS
from ..core.policy import (
    FP32IslandFn,
    _is_conv_3d_path,
    _is_final_output_head,
    _is_moe_protected_param,
    _segment_matches,
)  # fmt: skip
from ..kernels._ext_loader import try_load_cpp_extension
from ._muon_moe_lazy import ensure_moe_lazy_schedules, flush_lazy_experts_impl
from ._muon_pe_ops import apply_normuon_post_ortho
from ._muon_pe_ops import polar_express_ortho as polar_express_ortho
from ._muon_policy import (
    can_use_fast_syrk,
    dispatch_muon_momentum_and_ortho,
    partition_muon_aux,
    run_aux_groups,
    run_norm_sq_pe,
    step_muon_group_one,
    validate_muon_config,
    writeback_muon_param,
)
from ._muon_sparse_tile import compute_muon_memory_bytes
from ._muon_state_io import (
    export_muon_state_dict,
    get_sparse_ages,
    import_muon_state_dict,
    step_muon_sparse_tile,
    write_sparse_subtile,
)
from ._shared import group_tied_params as _group_tied_params
from ._shared import import_mlx_utils as _import_mlx_utils
from ._shared import sum_tied_grads as _sum_tied_grads
from .adamw import ZipSRAdamW

LrOrSchedule = float | Callable[[int], float]

_NS5_COEFFS: tuple[float, float, float] = NS5_COEFFS
_MUON_EXCLUDED_SEGMENTS: frozenset[str] = MUON_EXCLUDED_SEGMENTS
_MUON_EXCLUDED_SUFFIXES: tuple[str, ...] = MUON_EXCLUDED_SUFFIXES
_MUON_CKPT_FORMAT = "zipsr_mlx_muon_v1"
_MUON_SCHEMA_VERSION = 1


@dataclasses.dataclass(frozen=True)
class ZipSRMuonConfig:
    """Immutable configuration for ZipSR-Muon (hard-locks BF16/FP32 Polar Express).

    `polar_express_variant` defaults to `"nanochat_prebaked_1p02"` for backward
    compatibility; for `INT8-UE8M0` `ZipSRMuon`, explicitly setting
    `polar_express_variant="smooth_knee_8bit_1p02"` is recommended (optional
    `"smooth_knee_6bit_1p02"` is also available; `"smooth_knee_4bit_1p02"` is
    intentionally omitted and rejected with `ValueError`).
    """

    learning_rate: float = 0.02
    momentum: float = 0.95
    nesterov: bool = True
    weight_decay: float = 0.0
    ortho_method: str = "polar_express"
    polar_express_variant: str = "nanochat_prebaked_1p02"
    ortho_steps: int = 5
    use_normuon: bool = False
    normuon_beta2: float = 0.95
    normuon_eps: float = 1e-10
    normuon_dtype: str = "float32"
    cwd_2d_only: bool = False
    work_dtype: str = "bfloat16"
    n_rounds: int = 7
    seed: int = 42
    seed_mode: str = "fnv1a_64"
    ortho_precond: str = "none"
    adjust_lr_mode: str = "match_shape"
    sparse_tile_frac: float = 1.0
    sparse_tile_mode: str = "2d"
    sparse_tile_ffn_only: bool = True

    def __post_init__(self) -> None:
        validate_muon_config(self)


def is_muon_2d_param(paths: list[str], shape: tuple[int, ...]) -> bool:
    """Explicit 2D trunk whitelist (never derived by inverting is_fp32_island)."""
    if len(shape) != 2 or shape[0] <= 1 or shape[1] <= 1 or not paths:
        return False
    for raw_path in paths:
        segs = raw_path.lower().split(".")
        if _is_final_output_head(segs) or _is_moe_protected_param(segs, shape):
            return False
        if _is_conv_3d_path(segs):
            return False
        if any(_segment_matches(s, _MUON_EXCLUDED_SEGMENTS, _MUON_EXCLUDED_SUFFIXES) for s in segs):
            return False
    return True


class ZipSRMuon:
    """Masterless BF16-SR + INT8-RTN/UE8M0 Muon with ZipSRAdamW auxiliary parameters.

    `polar_express_variant` defaults to `"nanochat_prebaked_1p02"`; for `INT8-UE8M0`
    `ZipSRMuon`, explicitly passing `polar_express_variant="smooth_knee_8bit_1p02"` is
    recommended (never divide `*_1p02` coefficients a second time; `float16` forbidden).
    3D MoE `SwitchLinear` expert tensors run natively via bounded-expert microbatched
    Polar Express (routers, gates, conv3d, and final output heads stay on `aux_optimizer`).
    """

    def __init__(
        self,
        learning_rate: LrOrSchedule = 0.02, *,
        momentum: float = 0.95, nesterov: bool = True, weight_decay: float = 0.0,
        ortho_method: str = "polar_express", polar_express_variant: str = "nanochat_prebaked_1p02",
        ortho_steps: int = 5, use_normuon: bool = False, normuon_beta2: float = 0.95,
        normuon_eps: float = 1e-10, normuon_dtype: str = "float32", cwd_2d_only: bool = False,
        work_dtype: str = "bfloat16", n_rounds: int = 7, seed: int = 42, seed_mode: str = "fnv1a_64",
        aux_lr: LrOrSchedule = 3e-4, aux_betas: tuple[float, float] = (0.9, 0.999),
        aux_eps: float = 1e-8, aux_weight_decay: float = 0.01, aux_use_cautious: bool = True,
        aux_cautious_max_scale: float | None = None, fp32_island_fn: FP32IslandFn | None = None,
        ortho_precond: str = "none", adjust_lr_mode: str = "match_shape",
        sparse_tile_frac: float = 1.0, sparse_tile_mode: str = "2d",
        sparse_tile_ffn_only: bool = True, use_cpp_extension: bool = True,
    ) -> None:  # fmt: skip
        self._lr_source = learning_rate
        self._last_lr = 0.0 if callable(learning_rate) else float(learning_rate)
        self.config = ZipSRMuonConfig(
            learning_rate=self._last_lr, momentum=momentum, nesterov=nesterov,
            weight_decay=weight_decay, ortho_method=ortho_method,
            polar_express_variant=polar_express_variant, ortho_steps=ortho_steps,
            use_normuon=use_normuon, normuon_beta2=normuon_beta2, normuon_eps=normuon_eps,
            normuon_dtype=normuon_dtype, cwd_2d_only=cwd_2d_only, work_dtype=work_dtype,
            n_rounds=n_rounds, seed=seed, seed_mode=seed_mode, ortho_precond=ortho_precond,
            adjust_lr_mode=adjust_lr_mode, sparse_tile_frac=sparse_tile_frac,
            sparse_tile_mode=sparse_tile_mode, sparse_tile_ffn_only=sparse_tile_ffn_only,
        )  # fmt: skip
        self.aux_optimizer = ZipSRAdamW(
            aux_lr, betas=aux_betas, eps=aux_eps, weight_decay=aux_weight_decay,
            use_cautious=aux_use_cautious, n_rounds=n_rounds, seed=seed,
            cautious_max_scale=aux_cautious_max_scale, fp32_island_fn=fp32_island_fn,
        )  # fmt: skip
        self._ext = (
            try_load_cpp_extension(
                strict=False, required_symbols=("zipsr_muon_int8_step", "zipsr_muon_writeback")
            )
            if use_cpp_extension
            else None
        )
        self.step_num = 0
        self.muon_state: dict[str, tuple[Any, Any]] = {}
        self.normuon_v: dict[str, Any] = {}
        self._muon_weight_bytes: dict[str, int] = {}
        self._sparse_ages: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._sparse_steps: dict[str, int] = {}
        self._bound_model_ref: weakref.ref[Any] | None = None
        self._moe_last_step: dict[str, Any] = {}
        self._moe_lazy_dirty: dict[str, bool] = {}
        self._moe_lazy_sched: Any | None = None
        self._moe_lazy_sched_nd: Any | None = None

    @property
    def using_cpp_extension(self) -> bool:
        """Return True when the compiled C++ zero-CoW Muon Primitive extension is active."""
        return self._ext is not None

    @property
    def learning_rate(self) -> float:
        return self._last_lr

    def _resolve_lr(self, step0: int, lr_override: float | None) -> float:
        if lr_override is not None:
            return float(lr_override)
        return (
            float(self._lr_source(step0)) if callable(self._lr_source) else float(self._lr_source)
        )

    def _pop_momentum(self, name: str, shape: tuple[int, int], mx: Any) -> tuple[bool, Any, Any]:
        if name not in self.muon_state:
            rows, cols = shape
            return (
                True, mx.zeros((rows, cols), dtype=mx.int8),
                mx.full((rows, (cols + 127) // 128), 127, dtype=mx.uint8),
            )  # fmt: skip
        mq_in, ms_in = self.muon_state.pop(name)
        return False, mq_in, ms_in

    def _eval_and_normuon(self, name: str, mq_out: Any, ms_out: Any, o_t: Any, mx: Any) -> Any:
        cfg = self.config
        if cfg.use_normuon:
            o_t, v_new = apply_normuon_post_ortho(
                o_t, self.normuon_v.pop(name, None), beta2=cfg.normuon_beta2,
                eps=cfg.normuon_eps, v_dtype=cfg.normuon_dtype,
            )  # fmt: skip
            mx.eval(mq_out, ms_out, o_t, v_new)
            self.normuon_v[name] = v_new
        else:
            mx.eval(mq_out, ms_out, o_t)
        return o_t

    def _get_sparse_ages(self, name: str, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
        return get_sparse_ages(self._sparse_ages, self._sparse_steps, name, shape)

    def _write_sparse_subtile(
        self, name: str, p: Any, o_sub: Any, luts: tuple[np.ndarray, np.ndarray],
        step_bc: int, lr_f: float, mx: Any,
    ) -> Any:  # fmt: skip
        return write_sparse_subtile(self, name, p, o_sub, luts, step_bc, lr_f, mx)

    def _step_muon_sparse_tile(
        self, name: str, p: Any, upd_u16: Any, step_bc: int, lr_f: float, mx: Any
    ) -> Any:
        return step_muon_sparse_tile(self, name, p, upd_u16, step_bc, lr_f, mx)

    def _detach_and_writeback(
        self,
        name: str,
        p_box: list[Any],
        o_t: Any,
        step_bc: int,
        lr_f: float,
        mx: Any,
        model: Any | None,
        paths: list[str] | None,
        tree_unflatten: Any | None,
    ) -> Any:
        p_dt = p_box[0].dtype
        if model is not None and paths and tree_unflatten is not None:
            model.update(tree_unflatten([(pt, mx.zeros((0,), dtype=p_dt)) for pt in paths]))
        p_new = writeback_muon_param(
            name, p_box.pop(), o_t, self.config, step_bc, lr_f, mx, ext=self._ext
        )
        del o_t
        mx.eval(p_new)
        return p_new

    def _run_norm_sq_pe(self, upd_box: list[Any], sq_box: list[Any], tall: bool, mx: Any) -> Any:
        return run_norm_sq_pe(self.config, self._ext, upd_box, sq_box, tall, mx)

    def _dispatch_muon_momentum_and_ortho(
        self, name: str, g: Any, mq_box: list[Any], ms_box: list[Any],
        shape: tuple[int, int], nbytes: int, fast_syrk: bool, is_first: bool, mx: Any,
    ) -> tuple[Any, Any, Any, bool]:  # fmt: skip
        return dispatch_muon_momentum_and_ortho(
            self, name, g, mq_box, ms_box, shape, nbytes, fast_syrk, is_first, mx
        )

    def _pop_momentum_boxes(
        self, name: str, shape: tuple[int, int], mx: Any
    ) -> tuple[bool, list[Any], list[Any]]:
        is_first, mq_in, ms_in = self._pop_momentum(name, shape, mx)
        return is_first, [mq_in], [ms_in]

    def _step_muon_param_box(
        self, name: str, p_box: list[Any], g: Any, step_bc: int, lr_f: float, mx: Any,
        *, model: Any | None = None, paths: list[str] | None = None, tree_unflatten: Any | None = None,
    ) -> Any:  # fmt: skip
        if getattr(mx, "float16", object()) in (p_box[0].dtype, g.dtype):
            raise ValueError(f"ZipSRMuon param {name!r} forbids float16; cast to bfloat16/float32.")
        shape = (int(p_box[0].shape[0]), int(p_box[0].shape[1]))
        is_first, mq_box, ms_box = self._pop_momentum_boxes(name, shape, mx)
        mq_out, ms_out, payload, is_sparse = self._dispatch_muon_momentum_and_ortho(
            name, g, mq_box, ms_box, shape, int(p_box[0].nbytes),
            self._can_use_fast_syrk(name, shape), is_first, mx,
        )  # fmt: skip
        if is_sparse:
            p_new = self._step_muon_sparse_tile(name, p_box.pop(), payload, step_bc, lr_f, mx)
            mx.eval(p_new)
            return p_new
        return self._detach_and_writeback(
            name, p_box, self._eval_and_normuon(name, mq_out, ms_out, payload, mx),
            step_bc, lr_f, mx, model, paths, tree_unflatten,
        )  # fmt: skip

    def _can_use_fast_syrk(self, name: str, shape: tuple[int, int]) -> bool:
        return can_use_fast_syrk(self, name, shape)

    def _step_muon_param(
        self,
        name: str,
        p: Any,
        g: Any,
        step_bc: int,
        lr_f: float,
        mx: Any,
        *,
        model: Any | None = None,
        paths: list[str] | None = None,
        tree_unflatten: Any | None = None,
    ) -> Any:
        p_box = [p]
        del p
        return self._step_muon_param_box(
            name, p_box, g, step_bc, lr_f, mx,
            model=model, paths=paths, tree_unflatten=tree_unflatten,
        )  # fmt: skip

    def _step_muon_group_one(
        self,
        model: Any,
        paths: list[str],
        p_box: list[Any],
        grad: Any,
        step_bc: int,
        mx: Any,
        tree_unflatten: Any,
        expert_counts: Any | None,
        *,
        lazy_experts: bool = False,
    ) -> Any:
        return step_muon_group_one(
            self, model, paths, p_box, grad, step_bc, mx, tree_unflatten, expert_counts,
            lazy_experts=lazy_experts,
        )  # fmt: skip

    def _run_muon_groups(
        self, model: Any, muon_g: list[tuple[list[str], Any]],
        flat_g: dict[str, Any], step_bc: int, mx: Any, tree_unflatten: Any,
        *, expert_counts: Any | None = None, lazy_experts: bool = False,
    ) -> None:  # fmt: skip
        while muon_g:
            paths, param = muon_g.pop(0)
            grad = _sum_tied_grads(paths, flat_g, mx)
            if grad is None:
                del param
                continue
            p_box = [param]
            del param
            p_new = self._step_muon_group_one(
                model, paths, p_box, grad, step_bc, mx, tree_unflatten, expert_counts,
                lazy_experts=lazy_experts,
            )  # fmt: skip
            model.update(tree_unflatten([(path, p_new) for path in paths]))
            del grad, p_new

    def step_model(
        self,
        model: Any,
        grads: Any,
        *,
        lr: float | None = None,
        aux_lr: float | None = None,
        expert_counts: dict[str, Any] | Any | None = None,
        lazy_experts: bool = False,
    ) -> float:
        """Execute one hybrid step: Muon 2D/3D-MoE trunk + ZipSRAdamW auxiliary params.

        When ``lazy_experts=True``, 3D MoE experts run zero-drift sparse Muon
        (``inactive_wd_only`` semantics with O(1) prefix log-WD catchup and no stale
        orthogonalization steps). Call ``flush_lazy_experts(model)`` before eval or
        safetensors export; ``state_dict()`` flushes automatically (fail-closed if
        the bound model weakref has expired).
        """
        mx, tree_flatten, tree_unflatten = _import_mlx_utils()
        try:
            self._bound_model_ref = weakref.ref(model)
        except TypeError:
            self._bound_model_ref = None
        if not lazy_experts and any(self._moe_lazy_dirty.values()):
            self.flush_lazy_experts(model)
        self._last_lr = self._resolve_lr(self.step_num, lr)
        step_bc = self.step_num + 1
        if lazy_experts or self._moe_lazy_sched is not None:
            ensure_moe_lazy_schedules(self, self._last_lr, step_bc)
        flat_g = dict(tree_flatten(grads))
        muon_g, aux_g = partition_muon_aux(
            _group_tied_params(list(tree_flatten(model.trainable_parameters()))),
            is_muon_2d_param,
        )
        self._run_muon_groups(
            model, muon_g, flat_g, step_bc, mx, tree_unflatten,
            expert_counts=expert_counts, lazy_experts=lazy_experts,
        )  # fmt: skip
        run_aux_groups(model, self.aux_optimizer, aux_g, flat_g, aux_lr, mx, tree_unflatten)
        self.step_num = step_bc
        return self._last_lr

    def flush_lazy_experts(self, model: Any | None = None) -> int:
        """Catch up any dirty lazy 3D MoE experts to ``step_num`` (0-bit idempotent)."""
        return flush_lazy_experts_impl(self, model=model)

    # mlx.optimizers.Optimizer protocol methods (for mlx_lm.tuner.trainer compatibility).
    def init(self, parameters: Any) -> None:
        """Initialize optimizer state skeleton matching MLX Optimizer protocol."""
        del parameters

    def update(self, model: Any, gradients: Any) -> None:
        """MLX Optimizer protocol update entrypoint delegating to step_model."""
        self.step_model(model, gradients)

    def apply_gradients(self, gradients: Any, model: Any) -> Any:
        """MLX Optimizer protocol apply_gradients (returns updated model parameters)."""
        self.step_model(model, gradients)
        return model.parameters() if hasattr(model, "parameters") else model

    @property
    def step(self) -> Any:
        mx = _import_mlx_utils()[0]
        return mx.array(self.step_num, dtype=getattr(mx, "uint64", mx.uint32))

    @property
    def state(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "learning_rate": self._last_lr,
            "muon_state": self.muon_state,
            "normuon_v": self.normuon_v,
        }

    @state.setter
    def state(self, val: dict[str, Any]) -> None:
        st = val.get("step", self.step_num)
        self.step_num = int(st.item()) if hasattr(st, "item") else int(st)
        if "muon_state" in val:
            self.muon_state = dict(val["muon_state"])
        if "normuon_v" in val:
            self.normuon_v = dict(val["normuon_v"])

    def memory_summary(self) -> dict[str, Any]:
        """Exact shape-derived byte accounting (never hardcodes 0.003 B/p)."""
        summary = compute_muon_memory_bytes(
            self.muon_state, self._muon_weight_bytes, self.normuon_v, self._sparse_ages
        )
        moe_ls_b = sum(int(v.nbytes) for v in self._moe_last_step.values())
        return {
            **summary,
            "moe_last_step_bytes": moe_ls_b,
            "aux": self.aux_optimizer.memory_summary(),
        }

    def state_dict(self) -> dict[str, Any]:
        """Export Schema v1 pure-JSON metadata + flat MLX tensor dict (auto-flushes lazy MoE)."""
        self.flush_lazy_experts()
        return export_muon_state_dict(self, _import_mlx_utils()[0])

    def load_state_dict(self, state: dict[str, Any], *, strict_config: bool = True) -> None:
        """Fail-closed atomic restore of Muon, NorMuon, sparse ages, and aux AdamW."""
        import_muon_state_dict(self, state, strict_config=strict_config)
