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

from typing import Any, Callable, Union

from ..core.policy import (
    StepScalars,
    ZipSRConfig,
    compute_step_scalars,
    is_fp32_island,
    is_no_decay_param,
)
from ..kernels.metal_dispatch import launch_adamw_block128

LrOrSchedule = Union[float, Callable[[int], float]]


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


def _sum_tied_grads(paths: list[str], flat_g: dict[str, Any]) -> Any | None:
    acc: Any | None = None
    for path in paths:
        g = flat_g.pop(path, None)
        if g is None:
            continue
        acc = g if acc is None else (acc + g)
    return acc


class ZipSRAdamW:
    """Masterless BF16-SR + block-128 NF4/Dyn4 AdamW with FP32 Emb32/LN32 islands.

    Designed for explicit custom MLX / ``mlx-lm`` training loops via ``step_model()``.
    Evaluates and updates each parameter immediately (chunked ``mx.eval`` + per-leaf
    ``model.update``) so Apple Silicon unified memory stays near ``peak/active ~= 1.01x``.

    Note: ``v0.1.0`` does not inherit from ``mlx.optimizers.Optimizer`` and cannot be
    passed directly into ``mlx_lm.tuner.trainer.train()`` (which wraps updates in
    ``mx.compile``). LR callables follow MLX's ``0``-based step convention.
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
    ) -> None:
        self._lr_source = learning_rate
        base_lr = 0.0 if callable(learning_rate) else float(learning_rate)
        self._last_lr = base_lr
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
        )
        self.step_num = 0
        self.q_state: dict[str, tuple[Any, Any, Any, Any]] = {}
        self.fp32_state: dict[str, tuple[Any, Any, Any]] = {}
        self.zipsr_tensors = 0
        self.fp32_tensors = 0
        self.zipsr_params = 0
        self.fp32_params = 0

    @property
    def learning_rate(self) -> float:
        """Return the most recently resolved learning rate (or base float)."""
        return self._last_lr

    def _current_lr(self, step0: int) -> float:
        if callable(self._lr_source):
            return float(self._lr_source(step0))
        return float(self._lr_source)

    def _step_zipsr_param(
        self,
        name: str,
        p: Any,
        g: Any,
        step_bc: int,
        scalars: StepScalars,
    ) -> Any:
        mx, _, _ = _import_mlx_utils()
        is_first = name not in self.q_state
        seed = _stable_param_seed(self.config.seed, name)
        out = launch_adamw_block128(
            p.reshape((-1,)).view(mx.uint16),
            g.reshape((-1,)).astype(mx.float32),
            self._acquire_q_state(name, int(p.size), mx),
            numel=int(p.size),
            scalars=scalars,
            seed=seed,
            step=step_bc,
            is_first=is_first,
            cfg=self.config,
        )
        p_new = out[0].view(mx.bfloat16).reshape(p.shape)
        mx.eval(p_new, *out[1:])
        self.q_state[name] = (out[1], out[2], out[3], out[4])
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

    def _step_fp32_param(self, name: str, p: Any, g: Any, sc: StepScalars) -> Any:
        mx, _, _ = _import_mlx_utils()
        if name in self.fp32_state:
            w32, m32, v32 = self.fp32_state.pop(name)
        else:
            self.fp32_tensors += 1
            self.fp32_params += int(p.size)
            w32 = p.astype(mx.float32)
            m32 = mx.zeros_like(w32)
            v32 = mx.zeros_like(w32)
        g32 = g.astype(mx.float32)
        m32 = sc.beta1 * m32 + sc.one_m_beta1 * g32
        v32 = sc.beta2 * v32 + sc.one_m_beta2 * (g32 * g32)
        lr_wd = 0.0 if is_no_decay_param(name, tuple(p.shape)) else sc.lr_wd_host
        w32 = (
            w32
            - lr_wd * w32
            - sc.lr * (m32 * sc.inv_bc1) / (mx.sqrt(v32) * sc.inv_sqrt_bc2 + sc.eps)
        )
        p_new = w32.astype(p.dtype)
        mx.eval(p_new, w32, m32, v32)
        self.fp32_state[name] = (w32, m32, v32)
        return p_new

    def _update_single(
        self, name: str, p: Any, g: Any, step_bc: int, sc: StepScalars, mx: Any
    ) -> Any:
        if (
            is_fp32_island(name, tuple(p.shape), block_size=self.config.block_size)
            or p.dtype != mx.bfloat16
        ):
            return self._step_fp32_param(name, p, g, sc)
        if is_no_decay_param(name, tuple(p.shape)) and sc.lr_wd_host != 0.0:
            sc = compute_step_scalars(
                ZipSRConfig(**{**self.config.__dict__, "weight_decay": 0.0}),
                step_bc,
                lr_override=self._last_lr,
            )
        return self._step_zipsr_param(name, p, g, step_bc, sc)

    def _update_group(
        self,
        model: Any,
        paths: list[str],
        param: Any,
        grad: Any,
        step_bc: int,
        sc: StepScalars,
        mx: Any,
        tree_unflatten: Any,
    ) -> None:
        p_new = self._update_single(paths[0], param, grad, step_bc, sc, mx)
        model.update(tree_unflatten([(path, p_new) for path in paths]))
        del param, grad, p_new

    def step_model(self, model: Any, grads: Any, *, lr: float | None = None) -> float:
        """Apply one optimizer step updating each parameter leaf immediately to avoid CoW."""
        mx, tree_flatten, tree_unflatten = _import_mlx_utils()
        self._last_lr = self._current_lr(self.step_num) if lr is None else float(lr)
        step_bc = self.step_num + 1
        sc = compute_step_scalars(self.config, step_bc, lr_override=self._last_lr)
        flat_g = dict(tree_flatten(grads))
        groups = _group_tied_params(list(tree_flatten(model.trainable_parameters())))
        while groups:
            paths, param = groups.pop(0)
            if (grad := _sum_tied_grads(paths, flat_g)) is not None:
                self._update_group(model, paths, param, grad, step_bc, sc, mx, tree_unflatten)
            del param
        self.step_num = step_bc
        return self._last_lr

    def memory_summary(self) -> dict[str, int]:
        """Return parameter and tensor counts partitioned by 4-bit trunk vs FP32 island."""
        return {
            "zipsr_tensors": self.zipsr_tensors,
            "zipsr_params": self.zipsr_params,
            "fp32_island_tensors": self.fp32_tensors,
            "fp32_island_params": self.fp32_params,
        }
