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
import math
from collections.abc import Callable
from typing import Any

import numpy as np

from ..core.arch_tokens import MUON_EXCLUDED_SEGMENTS, MUON_EXCLUDED_SUFFIXES
from ..core.constants import (
    NS5_COEFFS,
    POLAR_EXPRESS_COEFFS,
    resolve_polar_express_coeffs,
)
from ..core.policy import (
    FP32IslandFn,
    _is_conv_3d_path,
    _is_final_output_head,
    _is_moe_protected_param,
    _segment_matches,
    is_no_decay_param,
)  # fmt: skip
from ..kernels._ext_loader import try_load_cpp_extension
from ._muon_moe3d import is_muon_3d_moe_param, step_muon_moe3d_param
from ._muon_pe_ops import (
    _pe_iterate_syrk,
    _syrk_or_matmul,
    apply_normuon_post_ortho,
    polar_express_ortho,
)
from ._muon_sparse_tile import (
    apply_sparse_normuon_post_ortho,
    compute_muon_memory_bytes,
    dispatch_muon_bf16_writeback,
    dispatch_muon_int8,
    gather_sparse_subtile,
    is_sparse_tile_eligible,
    prevalidate_muon_ckpt,
    resolve_muon_eff_lr_and_decay,
    select_sparse_tile_indices,
    validate_sta_muon_config,
    writeback_muon_sparse_tile,
)  # fmt: skip
from ._muon_sparse_tile import muon_param_seed as _muon_param_seed
from ._shared import (
    emit_fp16_warning as _emit_fp16_warning,
)  # fmt: skip
from ._shared import (
    group_tied_params as _group_tied_params,
)
from ._shared import (
    import_mlx_utils as _import_mlx_utils,
)
from ._shared import (
    sum_tied_grads as _sum_tied_grads,
)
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
        _validate_muon_config(self)


def _validate_muon_config(cfg: ZipSRMuonConfig) -> None:
    if not (math.isfinite(cfg.learning_rate) and cfg.learning_rate >= 0.0):
        raise ValueError(f"learning_rate must be finite and >= 0, got {cfg.learning_rate}")
    if not (0.0 <= cfg.momentum < 1.0):
        raise ValueError(f"momentum must lie in [0, 1), got {cfg.momentum}")
    if not (math.isfinite(cfg.weight_decay) and cfg.weight_decay >= 0.0):
        raise ValueError(f"weight_decay must be finite and >= 0, got {cfg.weight_decay}")
    if cfg.ortho_method not in ("polar_express", "ns5"):
        raise ValueError(f"Unsupported ortho_method: {cfg.ortho_method!r}")
    if cfg.polar_express_variant not in POLAR_EXPRESS_COEFFS:
        raise ValueError(f"Unsupported polar_express_variant: {cfg.polar_express_variant!r}")
    if cfg.ortho_steps < 1 or cfg.ortho_steps > 5:
        raise ValueError(f"ortho_steps must be in [1, 5], got {cfg.ortho_steps}")
    if not (0.0 <= cfg.normuon_beta2 < 1.0) or not (
        math.isfinite(cfg.normuon_eps) and cfg.normuon_eps > 0.0
    ):
        raise ValueError("normuon_beta2 must be in [0, 1) and normuon_eps > 0")
    if cfg.normuon_dtype not in ("float32", "bfloat16"):
        raise ValueError(f"normuon_dtype must be float32/bfloat16, got {cfg.normuon_dtype!r}")
    if cfg.work_dtype not in ("bfloat16", "float32"):
        raise ValueError(f"Polar Express forbids float16; got {cfg.work_dtype!r}")
    if cfg.seed_mode not in ("fnv1a_64", "hsdp_blake2b"):
        raise ValueError(f"Unsupported seed_mode: {cfg.seed_mode!r}")
    if cfg.n_rounds < 1:
        raise ValueError(f"n_rounds must be >= 1, got {cfg.n_rounds}")
    if cfg.ortho_method == "polar_express" and cfg.ortho_steps < 5:
        resolve_polar_express_coeffs(cfg.polar_express_variant, cfg.ortho_steps)
    validate_sta_muon_config(cfg)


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


def _writeback_muon_param(
    name: str, p: Any, o_t: Any, cfg: ZipSRMuonConfig, step_bc: int, lr_f: float, mx: Any,
    ext: Any | None = None,
) -> Any:  # fmt: skip
    rows, cols = int(p.shape[0]), int(p.shape[1])
    eff_lr, decay = resolve_muon_eff_lr_and_decay(
        lr_f, (rows, cols), o_t, cfg.adjust_lr_mode, cfg.weight_decay, mx
    )
    use_cwd = bool(cfg.cwd_2d_only and not is_no_decay_param(name, (rows, cols)))
    if p.dtype == mx.bfloat16:
        return dispatch_muon_bf16_writeback(
            p, o_t, decay, eff_lr, _muon_param_seed(cfg.seed, name, cfg.seed_mode),
            step_bc, cfg.n_rounds, use_cwd, mx, ext,
        )  # fmt: skip
    p32, o32 = p.astype(mx.float32), o_t.astype(mx.float32)
    eff_d = mx.where((p32 * o32) > 0.0, decay, 1.0) if use_cwd else decay
    return (p32 * eff_d - eff_lr * o32).astype(p.dtype)


def _partition_muon_aux(
    raw_groups: list[tuple[list[str], Any]],
) -> tuple[list[tuple[list[str], Any]], list[tuple[list[str], Any]]]:
    muon_g: list[tuple[list[str], Any]] = []
    aux_g: list[tuple[list[str], Any]] = []
    for paths, param in raw_groups:
        sh = tuple(param.shape)
        if is_muon_2d_param(paths, sh) or is_muon_3d_moe_param(paths, sh):
            muon_g.append((paths, param))
        else:
            aux_g.append((paths, param))
    return muon_g, aux_g


def _run_aux_groups(
    model: Any, aux: ZipSRAdamW, aux_g: list[tuple[list[str], Any]],
    flat_g: dict[str, Any], aux_lr: float | None, mx: Any, tree_unflatten: Any,
) -> None:  # fmt: skip
    aux._last_lr = aux._current_lr(aux.step_num) if aux_lr is None else float(aux_lr)
    aux_ctx = aux._build_step_ctx(mx, tree_unflatten)
    aux_sorted = aux._partition_groups(aux_g, mx)
    while aux_sorted:
        paths, param = aux_sorted.pop(0)
        if (grad := _sum_tied_grads(paths, flat_g, mx)) is not None:
            aux._update_group(model, paths, param, grad, aux_ctx)
            del grad
        del param
    if aux_ctx.fp16_paths and not aux._warned_fp16:
        aux._warned_fp16 = True
        _emit_fp16_warning(aux_ctx.fp16_paths)
    aux.step_num = aux_ctx.step_bc


class ZipSRMuon:
    """Masterless BF16-SR + INT8-RTN/UE8M0 Muon with ZipSRAdamW auxiliary parameters.

    `polar_express_variant` defaults to `"nanochat_prebaked_1p02"`; for `INT8-UE8M0`
    `ZipSRMuon`, explicitly passing `polar_express_variant="smooth_knee_8bit_1p02"` is
    recommended (never divide `*_1p02` coefficients a second time; `float16` forbidden).
    3D MoE `SwitchLinear` expert tensors automatically route to `aux_optimizer`.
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
        if name not in self._sparse_ages:
            n_cb = (shape[1] + 127) // 128
            self._sparse_ages[name] = (
                np.zeros((shape[0],), dtype=np.uint32), np.zeros((n_cb,), dtype=np.uint32),
            )  # fmt: skip
            self._sparse_steps[name] = 0
        return self._sparse_ages[name]

    def _write_sparse_subtile(
        self, name: str, p: Any, o_sub: Any, luts: tuple[np.ndarray, np.ndarray],
        step_bc: int, lr_f: float, mx: Any,
    ) -> Any:  # fmt: skip
        cfg = self.config
        eff_lr, decay = resolve_muon_eff_lr_and_decay(
            lr_f, (int(o_sub.shape[0]), int(o_sub.shape[1])), o_sub,
            cfg.adjust_lr_mode, cfg.weight_decay, mx,
        )  # fmt: skip
        use_cwd = bool(
            cfg.cwd_2d_only and not is_no_decay_param(name, (int(p.shape[0]), int(p.shape[1])))
        )
        return writeback_muon_sparse_tile(
            p, o_sub, luts[0], luts[1], decay=decay, eff_lr=eff_lr,
            seed=_muon_param_seed(cfg.seed, name, cfg.seed_mode),
            step_bc=step_bc, n_rounds=cfg.n_rounds, use_cwd=use_cwd, mx=mx,
        )  # fmt: skip

    def _step_muon_sparse_tile(
        self, name: str, p: Any, upd_u16: Any, step_bc: int, lr_f: float, mx: Any
    ) -> Any:
        cfg, shape = self.config, (int(p.shape[0]), int(p.shape[1]))
        r_age, c_age = self._get_sparse_ages(name, shape)
        r_idx, c_idx, r_lut, c_lut = select_sparse_tile_indices(
            r_age, c_age, shape, frac=cfg.sparse_tile_frac,
            mode=cfg.sparse_tile_mode, step_idx=self._sparse_steps[name],
        )  # fmt: skip
        self._sparse_steps[name] += 1
        o_sub = polar_express_ortho(
            gather_sparse_subtile(upd_u16.view(mx.bfloat16), r_idx, c_idx, mx),
            variant=cfg.polar_express_variant, steps=cfg.ortho_steps,
            work_dtype=cfg.work_dtype, ortho_method=cfg.ortho_method, ortho_precond=cfg.ortho_precond,
        )  # fmt: skip
        if cfg.use_normuon:
            o_sub, v_out = apply_sparse_normuon_post_ortho(
                o_sub, self.normuon_v.pop(name, None), r_idx, r_lut,
                normuon_fn=apply_normuon_post_ortho, beta2=cfg.normuon_beta2,
                eps=cfg.normuon_eps, v_dtype=cfg.normuon_dtype, mx=mx,
            )  # fmt: skip
            mx.eval(o_sub, v_out)
            self.normuon_v[name] = v_out
        return self._write_sparse_subtile(name, p, o_sub, (r_lut, c_lut), step_bc, lr_f, mx)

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
        p_new = _writeback_muon_param(
            name, p_box.pop(), o_t, self.config, step_bc, lr_f, mx, ext=self._ext
        )
        del o_t
        mx.eval(p_new)
        return p_new

    def _run_norm_sq_pe(self, upd_box: list[Any], sq_box: list[Any], tall: bool, mx: Any) -> Any:
        cfg = self.config
        coeffs = (
            resolve_polar_express_coeffs(cfg.polar_express_variant, cfg.ortho_steps)
            if cfg.ortho_method == "polar_express"
            else (_NS5_COEFFS,) * cfg.ortho_steps
        )
        eps = 1e-6 if cfg.ortho_method == "polar_express" else 1e-7
        upd_bf16 = upd_box.pop()
        blk_sq = sq_box.pop()
        if cfg.ortho_method == "polar_express" and cfg.ortho_steps < 5:
            g0_f = _syrk_or_matmul(upd_bf16, tall=tall, ext=self._ext, mx=mx).astype(mx.float32)
            inv_s = (1.0 / (mx.power(mx.sum(g0_f * g0_f), 0.25) + eps)).astype(mx.bfloat16)
            del g0_f
        else:
            mult = (
                1.0
                if cfg.polar_express_variant.endswith("_1p02")
                else (1.01 if cfg.ortho_method == "polar_express" else 1.0)
            )
            inv_s = (1.0 / (mx.sqrt(mx.sum(blk_sq)) * mult + eps)).astype(mx.bfloat16)
        x = upd_bf16 * inv_s
        del upd_bf16, blk_sq
        mx.eval(x)
        return _pe_iterate_syrk(x, coeffs, mx.bfloat16, mx, self._ext, tall=tall)

    def _dispatch_muon_momentum_and_ortho(
        self, name: str, g: Any, mq_box: list[Any], ms_box: list[Any],
        shape: tuple[int, int], nbytes: int, fast_syrk: bool, is_first: bool, mx: Any,
    ) -> tuple[Any, Any, Any, bool]:  # fmt: skip
        cfg = self.config
        if fast_syrk:
            mq_out, ms_out, upd_b, blk_sq = dispatch_muon_int8(
                name, g, mq_box.pop(), ms_box.pop(), cfg, is_first, mx, self._ext,
                return_norm_sq=True,
            )  # fmt: skip
            mx.eval(mq_out, ms_out, upd_b, blk_sq)
            self.muon_state[name], self._muon_weight_bytes[name] = (mq_out, ms_out), nbytes
            upd_box, sq_box = [upd_b], [blk_sq]
            del upd_b, blk_sq
            o_t = self._run_norm_sq_pe(upd_box, sq_box, shape[0] > shape[1], mx)
            return mq_out, ms_out, o_t, False
        mq_out, ms_out, upd_u16 = dispatch_muon_int8(
            name, g, mq_box.pop(), ms_box.pop(), cfg, is_first, mx, self._ext
        )
        mx.eval(mq_out, ms_out, upd_u16)
        self.muon_state[name], self._muon_weight_bytes[name] = (mq_out, ms_out), nbytes
        if is_sparse_tile_eligible(
            name, shape, ffn_only=cfg.sparse_tile_ffn_only, frac=cfg.sparse_tile_frac
        ):
            return mq_out, ms_out, upd_u16, True
        o_t = polar_express_ortho(
            upd_u16.view(mx.bfloat16), variant=cfg.polar_express_variant, steps=cfg.ortho_steps,
            work_dtype=cfg.work_dtype, ortho_method=cfg.ortho_method, ortho_precond=cfg.ortho_precond,
        )  # fmt: skip
        del upd_u16
        return mq_out, ms_out, o_t, False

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
        cfg = self.config
        return (
            self._ext is not None
            and cfg.ortho_precond == "none"
            and cfg.work_dtype == "bfloat16"
            and not is_sparse_tile_eligible(
                name, shape, ffn_only=cfg.sparse_tile_ffn_only, frac=cfg.sparse_tile_frac
            )
        )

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
    ) -> Any:
        if len(p_box[0].shape) != 3:
            return self._step_muon_param_box(
                paths[0],
                p_box,
                grad,
                step_bc,
                self._last_lr,
                mx,
                model=model,
                paths=paths,
                tree_unflatten=tree_unflatten,
            )
        mq_in, ms_in = self.muon_state.pop(paths[0], (None, None))
        mq_box, ms_box = [mq_in], [ms_in]
        del mq_in, ms_in
        ec = expert_counts.get(paths[0]) if isinstance(expert_counts, dict) else expert_counts
        p_dt = p_box[0].dtype
        model.update(tree_unflatten([(pt, mx.zeros((0,), dtype=p_dt)) for pt in paths]))
        p_new, mq_out, ms_out = step_muon_moe3d_param(
            paths[0],
            p_box.pop(),
            grad,
            mq_box.pop(),
            ms_box.pop(),
            expert_counts=ec,
            cfg=self.config,
            step_bc=step_bc,
            lr_f=self._last_lr,
            mx=mx,
            ext=self._ext,
        )
        self.muon_state[paths[0]] = (mq_out, ms_out)
        self._muon_weight_bytes[paths[0]] = int(p_new.nbytes)
        mx.eval(p_new, mq_out, ms_out)
        return p_new

    def _run_muon_groups(
        self, model: Any, muon_g: list[tuple[list[str], Any]],
        flat_g: dict[str, Any], step_bc: int, mx: Any, tree_unflatten: Any,
        *, expert_counts: Any | None = None,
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
                model, paths, p_box, grad, step_bc, mx, tree_unflatten, expert_counts
            )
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
    ) -> float:
        """Execute one hybrid step: Muon 2D/3D-MoE trunk + ZipSRAdamW auxiliary params."""
        mx, tree_flatten, tree_unflatten = _import_mlx_utils()
        self._last_lr = self._resolve_lr(self.step_num, lr)
        flat_g = dict(tree_flatten(grads))
        muon_g, aux_g = _partition_muon_aux(
            _group_tied_params(list(tree_flatten(model.trainable_parameters())))
        )
        self._run_muon_groups(
            model,
            muon_g,
            flat_g,
            self.step_num + 1,
            mx,
            tree_unflatten,
            expert_counts=expert_counts,
        )
        _run_aux_groups(model, self.aux_optimizer, aux_g, flat_g, aux_lr, mx, tree_unflatten)
        self.step_num += 1
        return self._last_lr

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
        return {**summary, "aux": self.aux_optimizer.memory_summary()}

    def state_dict(self) -> dict[str, Any]:
        """Export Schema v1 pure-JSON metadata + flat MLX tensor dict (zero pickle)."""
        mx = _import_mlx_utils()[0]
        tensors: dict[str, Any] = {}
        for name in sorted(self.muon_state):
            tensors[f"muon.{name}.mq"], tensors[f"muon.{name}.ms"] = self.muon_state[name]
        for name in sorted(self.normuon_v):
            tensors[f"normuon.{name}.v"] = self.normuon_v[name]
        if tensors:
            mx.eval(*tensors.values())
        meta: dict[str, Any] = {
            "schema_version": _MUON_SCHEMA_VERSION, "format": _MUON_CKPT_FORMAT,
            "step_num": int(self.step_num), "last_lr": float(self._last_lr),
            "config": dataclasses.asdict(self.config),
            "muon_keys": sorted(self.muon_state), "normuon_keys": sorted(self.normuon_v),
            "weight_bytes": dict(self._muon_weight_bytes),
        }  # fmt: skip
        if self._sparse_ages:
            meta["sparse_ages"] = {
                k: [r.tolist(), c.tolist()] for k, (r, c) in sorted(self._sparse_ages.items())
            }
            meta["sparse_steps"] = {k: int(v) for k, v in sorted(self._sparse_steps.items())}
        return {"meta": meta, "tensors": tensors, "aux": self.aux_optimizer.state_dict()}

    def load_state_dict(self, state: dict[str, Any], *, strict_config: bool = True) -> None:
        """Fail-closed atomic restore of Muon, NorMuon, sparse ages, and aux AdamW."""
        meta, parsed = prevalidate_muon_ckpt(state, _MUON_SCHEMA_VERSION, _MUON_CKPT_FORMAT)
        if strict_config and meta.get("config") != dataclasses.asdict(self.config):
            raise ValueError("ZipSRMuon checkpoint config mismatch")
        self.aux_optimizer.load_state_dict(state["aux"], strict_config=strict_config)
        self.muon_state = parsed["muon_state"]
        self.normuon_v = parsed["normuon_v"]
        self._muon_weight_bytes = parsed["weight_bytes"]
        self._sparse_ages = parsed["sparse_ages"]
        self._sparse_steps = parsed["sparse_steps"]
        self.step_num, self._last_lr = parsed["step_num"], parsed["last_lr"]
