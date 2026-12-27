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
import hashlib
import math
from typing import Any, Callable, Union

import numpy as np

from ..core.policy import (
    FP32IslandFn,
    _is_conv_3d_path,
    _is_final_output_head,
    _is_moe_protected_param,
    _segment_matches,
    is_no_decay_param,
)
from ..kernels.metal_dispatch import launch_muon_bf16_sr_writeback, launch_muon_int8
from ._muon_sparse_tile import (
    VALID_ORTHO_PRECONDS,
    apply_sparse_normuon_post_ortho,
    aurora_polar_express_run,
    compute_muon_memory_bytes,
    gather_sparse_subtile,
    is_sparse_tile_eligible,
    resolve_muon_eff_lr_and_decay,
    select_sparse_tile_indices,
    validate_sta_muon_config,
    writeback_muon_sparse_tile,
)
from .adamw import (
    ZipSRAdamW,
    _emit_fp16_warning,
    _fnv1a_64,
    _group_tied_params,
    _import_mlx_utils,
    _sum_tied_grads,
)

LrOrSchedule = Union[float, Callable[[int], float]]

# Polar Express coefficients (arXiv:2505.16932v5) plus optional prebaked 1.02 smooth-knee
# 8-bit/6-bit enums (recommended for INT8-UE8M0 ZipSRMuon: polar_express_variant="smooth_knee_8bit_1p02").
# NEVER divide any *_1p02 variant a second time by 1.01 or 1.02; 4-bit is intentionally omitted.
POLAR_EXPRESS_COEFFS: dict[str, tuple[tuple[float, float, float], ...]] = {
    "nanochat_prebaked_1p02": (
        (8.156554524902461, -22.48329292557795, 15.878769915207462),
        (4.042929935166739, -2.808917465908714, 0.5000178451051316),
        (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
        (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
        (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
    ),
    "paper_v5_1p01_unbuffered_last": (
        (8.205160414005574, -22.901934987056048, 16.460724910180314),
        (4.066395159942775, -2.861154086755143, 0.518399522669474),
        (3.909594904437915, -2.823351735039516, 0.525036976939003),
        (3.285564017198615, -2.415301959635945, 0.485294065527909),
        (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    ),
    "smooth_knee_8bit_1p02": (
        (5.16914933670535, -5.458679604344805, 0.7152506578368151),
        (4.220687660909013, -2.789131269816539, 0.5063764415977041),
        (2.375027047114492, -0.8977290981985204, 0.11991167167196295),
        (2.5788511291265164, -1.127670075384295, 0.09549050476844934),
        (2.2450830580065575, -1.5845122306118162, 0.3922058448115416),
    ),
    "smooth_knee_6bit_1p02": (
        (6.34646874301518, -12.843894068332762, 8.358881275785349),
        (1.7259322894870215, -0.9752680919831803, 0.16127647551032584),
        (2.138448662767934, 0.0020910318944648756, -1.5041434836500984),
        (1.4487628847153646, -1.8494137231463088, 0.7101523491141057),
        (3.5362270281033847, -1.7555261026555669, -18.020838133970628),
    ),
}
_NS5_COEFFS: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)
_MUON_EXCLUDED_SEGMENTS: frozenset[str] = frozenset(
    {
        "emb", "embed", "embedding", "embeddings", "tok_emb", "pos_emb",
        "embed_tokens", "tok_embeddings", "word_embeddings", "position_embeddings",
        "embed_positions", "embed_out", "lm_head", "wte", "wpe", "shared", "norm",
        "final_norm", "ln_f", "ln_1", "ln_2", "layernorm", "rmsnorm", "input_layernorm",
        "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm",
        "router", "bias", "lora", "lora_a", "lora_b", "a_log", "d_skip", "dt_bias",
        "shared_expert_gate",
    }
)  # fmt: skip
_MUON_EXCLUDED_SUFFIXES: tuple[str, ...] = (
    "_norm", "_layernorm", "_rmsnorm", "_embed", "_embeddings",
)  # fmt: skip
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


def _muon_param_seed(base_seed: int, name: str, seed_mode: str) -> int:
    if seed_mode == "hsdp_blake2b":
        digest = hashlib.blake2b(name.encode("utf-8"), digest_size=8).digest()
        return (int(base_seed) ^ int.from_bytes(digest, "little")) & 0xFFFFFFFFFFFFFFFF
    return (int(base_seed) ^ _fnv1a_64(name)) & 0xFFFFFFFFFFFFFFFF


def _resolve_work_dtype(work_dtype: str | Any, mx: Any) -> Any:
    fp16_dt = getattr(mx, "float16", None)
    if work_dtype == "float16" or (fp16_dt is not None and work_dtype == fp16_dt):
        raise ValueError(
            "Polar Express forbids float16 due to exponent overflow; use bfloat16/float32."
        )
    if work_dtype in ("bfloat16", mx.bfloat16):
        return mx.bfloat16
    if work_dtype in ("float32", mx.float32):
        return mx.float32
    raise ValueError(f"Unsupported Polar Express work_dtype: {work_dtype!r}")


_PE_COMPILE_CACHE: dict[tuple[int, str, tuple[tuple[float, float, float], ...]], Any] = {}


def _get_compiled_pe_fn(mx: Any, coeffs: tuple[tuple[float, float, float], ...], w_dt: Any) -> Any:
    key = (id(mx), str(w_dt), coeffs)
    cached = _PE_COMPILE_CACHE.get(key)
    if cached is not None:
        return cached

    def _pe_core(x: Any) -> Any:
        for ak, bk, ck in coeffs:
            gram = mx.matmul(x, x.T)
            g2 = mx.matmul(gram, gram)
            b_mat = (bk * gram.astype(mx.float32) + ck * g2.astype(mx.float32)).astype(w_dt)
            x = (ak * x.astype(mx.float32) + mx.matmul(b_mat, x).astype(mx.float32)).astype(w_dt)
        return x

    compile_fn = getattr(mx, "compile", None)
    fn = compile_fn(_pe_core, shapeless=False) if callable(compile_fn) else _pe_core
    _PE_COMPILE_CACHE[key] = fn
    return fn


def _pe_iterate(x: Any, coeffs: tuple[tuple[float, float, float], ...], w_dt: Any, mx: Any) -> Any:
    """Run Polar Express iterations in one compiled graph with zero inner mx.eval calls."""
    return _get_compiled_pe_fn(mx, coeffs, w_dt)(x)


def polar_express_ortho(
    u: Any,
    *,
    variant: str = "nanochat_prebaked_1p02",
    steps: int = 5,
    work_dtype: str | Any = "bfloat16",
    ortho_method: str = "polar_express",
    ortho_precond: str = "none",
) -> Any:
    """Orthogonalize 2D matrix via Polar Express or NS-5 (optional Aurora precond)."""
    mx = _import_mlx_utils()[0]
    if len(u.shape) != 2 or ortho_method not in ("polar_express", "ns5"):
        raise ValueError(f"Invalid shape={u.shape} or ortho_method={ortho_method!r}")
    if variant not in POLAR_EXPRESS_COEFFS or not (1 <= steps <= 5):
        raise ValueError(f"Invalid variant={variant!r} or steps={steps}")
    if ortho_precond not in VALID_ORTHO_PRECONDS:
        raise ValueError(f"Unsupported ortho_precond: {ortho_precond!r}")
    w_dt = _resolve_work_dtype(work_dtype, mx)
    if getattr(u, "dtype", None) == getattr(mx, "float16", object()):
        raise ValueError("Polar Express forbids float16 input; cast to bfloat16 or float32.")
    coeffs = (
        POLAR_EXPRESS_COEFFS[variant][:steps]
        if ortho_method == "polar_express"
        else (_NS5_COEFFS,) * steps
    )
    if ortho_precond == "aurora_diag":
        return aurora_polar_express_run(u, coeffs, w_dt, ortho_method, _pe_iterate, mx)
    tall = int(u.shape[0]) > int(u.shape[1])
    x32 = (u.T if tall else u).astype(mx.float32)
    eps, mult = (1e-6, 1.01) if ortho_method == "polar_express" else (1e-7, 1.0)
    x = (x32 / (mx.sqrt(mx.sum(x32 * x32)) * mult + eps)).astype(w_dt)
    mx.eval(x)
    out = _pe_iterate(x, coeffs, w_dt, mx)
    res = mx.contiguous(out.T) if (tall and hasattr(mx, "contiguous")) else (out.T if tall else out)
    mx.eval(res)
    return res


def apply_normuon_post_ortho(
    o_t: Any,
    v_prev: Any | None,
    *,
    beta2: float = 0.95,
    eps: float = 1e-10,
    v_dtype: str = "float32",
) -> tuple[Any, Any]:
    """Post-ortho NorMuon row normalization (single-pass row-variance scaling, Frobenius-exact)."""
    mx = _import_mlx_utils()[0]
    cols = float(o_t.shape[-1])
    v_mean = mx.mean(o_t.astype(mx.float32) ** 2, axis=-1, keepdims=True)
    mx.eval(v_mean)
    v_new = (
        (1.0 - beta2) * v_mean
        if v_prev is None
        else (beta2 * v_prev.astype(mx.float32) + (1.0 - beta2) * v_mean)
    )
    row_s = 1.0 / (mx.sqrt(v_new) + eps)
    v_norm = mx.sqrt(mx.sum(v_mean) * cols)
    hat_norm = mx.sqrt(mx.sum(v_mean * (row_s * row_s)) * cols)
    eff_s = row_s * (v_norm / (hat_norm + eps))
    o_out = (o_t.astype(mx.float32) * eff_s).astype(o_t.dtype)
    v_out = v_new.astype(mx.float32 if v_dtype == "float32" else mx.bfloat16)
    mx.eval(o_out, v_out)
    return o_out, v_out


def _writeback_muon_param(
    name: str, p: Any, o_t: Any, cfg: ZipSRMuonConfig, step_bc: int, lr_f: float, mx: Any
) -> Any:
    rows, cols = int(p.shape[0]), int(p.shape[1])
    eff_lr, decay = resolve_muon_eff_lr_and_decay(
        lr_f, (rows, cols), o_t, cfg.adjust_lr_mode, cfg.weight_decay, mx
    )
    use_cwd = bool(cfg.cwd_2d_only and not is_no_decay_param(name, (rows, cols)))
    if p.dtype == mx.bfloat16:
        out = launch_muon_bf16_sr_writeback(
            p.reshape((-1,)).view(mx.uint16), o_t.reshape((-1,)),
            decay=decay, eff_lr=eff_lr,
            seed=_muon_param_seed(cfg.seed, name, cfg.seed_mode),
            step=step_bc, n_rounds=cfg.n_rounds, use_cwd=use_cwd,
        )  # fmt: skip
        return out.view(mx.bfloat16).reshape(p.shape)
    p32, o32 = p.astype(mx.float32), o_t.astype(mx.float32)
    eff_d = mx.where((p32 * o32) > 0.0, decay, 1.0) if use_cwd else decay
    return (p32 * eff_d - eff_lr * o32).astype(p.dtype)


def _partition_muon_aux(
    raw_groups: list[tuple[list[str], Any]],
) -> tuple[list[tuple[list[str], Any]], list[tuple[list[str], Any]]]:
    muon_g: list[tuple[list[str], Any]] = []
    aux_g: list[tuple[list[str], Any]] = []
    for paths, param in raw_groups:
        (muon_g if is_muon_2d_param(paths, tuple(param.shape)) else aux_g).append((paths, param))
    return muon_g, aux_g


def _run_aux_groups(
    model: Any,
    aux: ZipSRAdamW,
    aux_g: list[tuple[list[str], Any]],
    flat_g: dict[str, Any],
    aux_lr: float | None,
    mx: Any,
    tree_unflatten: Any,
) -> None:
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
        sparse_tile_ffn_only: bool = True,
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
        self.step_num = 0
        self.muon_state: dict[str, tuple[Any, Any]] = {}
        self.normuon_v: dict[str, Any] = {}
        self._muon_weight_bytes: dict[str, int] = {}
        self._sparse_ages: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._sparse_steps: dict[str, int] = {}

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
                True,
                mx.zeros((rows, cols), dtype=mx.int8),
                mx.full((rows, (cols + 127) // 128), 127, dtype=mx.uint8),
            )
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
                np.zeros((shape[0],), dtype=np.uint32),
                np.zeros((n_cb,), dtype=np.uint32),
            )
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
            work_dtype=cfg.work_dtype, ortho_method=cfg.ortho_method,
            ortho_precond=cfg.ortho_precond,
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

    def _step_muon_param(
        self, name: str, p: Any, g: Any, step_bc: int, lr_f: float, mx: Any
    ) -> Any:
        if getattr(mx, "float16", object()) in (p.dtype, g.dtype):
            raise ValueError(f"ZipSRMuon param {name!r} forbids float16; cast to bfloat16/float32.")
        cfg, shape = self.config, (int(p.shape[0]), int(p.shape[1]))
        is_first, mq_in, ms_in = self._pop_momentum(name, shape, mx)
        mq_out, ms_out, upd_u16 = launch_muon_int8(
            g, mq_in, ms_in, beta=cfg.momentum, is_first=is_first, nesterov=cfg.nesterov
        )
        mx.eval(mq_out, ms_out, upd_u16)
        del mq_in, ms_in
        self.muon_state[name], self._muon_weight_bytes[name] = (mq_out, ms_out), int(p.nbytes)
        if is_sparse_tile_eligible(
            name, shape, ffn_only=cfg.sparse_tile_ffn_only, frac=cfg.sparse_tile_frac
        ):
            p_new = self._step_muon_sparse_tile(name, p, upd_u16, step_bc, lr_f, mx)
            mx.eval(p_new)
            return p_new
        o_t = polar_express_ortho(
            upd_u16.view(mx.bfloat16), variant=cfg.polar_express_variant,
            steps=cfg.ortho_steps, work_dtype=cfg.work_dtype,
            ortho_method=cfg.ortho_method, ortho_precond=cfg.ortho_precond,
        )  # fmt: skip
        o_t = self._eval_and_normuon(name, mq_out, ms_out, o_t, mx)
        p_new = _writeback_muon_param(name, p, o_t, cfg, step_bc, lr_f, mx)
        mx.eval(p_new)
        return p_new

    def _run_muon_groups(
        self,
        model: Any,
        muon_g: list[tuple[list[str], Any]],
        flat_g: dict[str, Any],
        step_bc: int,
        mx: Any,
        tree_unflatten: Any,
    ) -> None:
        while muon_g:
            paths, param = muon_g.pop(0)
            if (grad := _sum_tied_grads(paths, flat_g, mx)) is not None:
                p_new = self._step_muon_param(paths[0], param, grad, step_bc, self._last_lr, mx)
                model.update(tree_unflatten([(path, p_new) for path in paths]))
                del grad, p_new
            del param

    def step_model(
        self, model: Any, grads: Any, *, lr: float | None = None, aux_lr: float | None = None
    ) -> float:
        """Execute one hybrid step: Muon 2D trunk per-leaf + ZipSRAdamW auxiliary params."""
        mx, tree_flatten, tree_unflatten = _import_mlx_utils()
        self._last_lr = self._resolve_lr(self.step_num, lr)
        flat_g = dict(tree_flatten(grads))
        muon_g, aux_g = _partition_muon_aux(
            _group_tied_params(list(tree_flatten(model.trainable_parameters())))
        )
        self._run_muon_groups(model, muon_g, flat_g, self.step_num + 1, mx, tree_unflatten)
        _run_aux_groups(model, self.aux_optimizer, aux_g, flat_g, aux_lr, mx, tree_unflatten)
        self.step_num += 1
        return self._last_lr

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
        """Fail-closed restore of Muon, optional NorMuon, sparse ages, and aux AdamW."""
        meta, tensors = state.get("meta"), state.get("tensors")
        if not isinstance(meta, dict) or not isinstance(tensors, dict):
            raise ValueError("Invalid ZipSRMuon checkpoint structure")
        if (
            meta.get("schema_version") != _MUON_SCHEMA_VERSION
            or meta.get("format") != _MUON_CKPT_FORMAT
        ):
            raise ValueError(f"Unsupported ZipSRMuon checkpoint header: {meta.get('format')!r}")
        if strict_config and meta.get("config") != dataclasses.asdict(self.config):
            raise ValueError("ZipSRMuon checkpoint config mismatch")
        new_muon = {
            n: (tensors[f"muon.{n}.mq"], tensors[f"muon.{n}.ms"]) for n in meta.get("muon_keys", [])
        }
        new_nm = {n: tensors[f"normuon.{n}.v"] for n in meta.get("normuon_keys", [])}
        self.aux_optimizer.load_state_dict(state["aux"], strict_config=strict_config)
        self.muon_state, self.normuon_v = new_muon, new_nm
        self._muon_weight_bytes = {
            str(k): int(v) for k, v in (meta.get("weight_bytes") or {}).items()
        }
        self._sparse_ages = {
            k: (np.asarray(v[0], dtype=np.uint32), np.asarray(v[1], dtype=np.uint32))
            for k, v in (meta.get("sparse_ages") or {}).items()
        }
        self._sparse_steps = {str(k): int(v) for k, v in (meta.get("sparse_steps") or {}).items()}
        self.step_num, self._last_lr = int(meta["step_num"]), float(meta["last_lr"])
