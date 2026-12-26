# Copyright 2026 A2O Labs (Apache-2.0).
"""Drop-in hybrid ZipSR-AdamW optimizer for Apple Silicon MLX and mlx-lm."""

from __future__ import annotations

from typing import Any, Callable, Union

from ..core.policy import StepScalars, ZipSRConfig, compute_step_scalars, is_fp32_island
from ..kernels.metal_dispatch import launch_adamw_block128

LrOrSchedule = Union[float, Callable[[int], float]]


def _import_mlx_utils() -> tuple[Any, Any, Any]:
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten

    return mx, tree_flatten, tree_unflatten


class ZipSRAdamW:
    """Masterless BF16-SR + block-128 NF4/Dyn4 AdamW with FP32 Emb32/LN32 islands.

    Evaluates each parameter update individually (`mx.eval`) so Apple Silicon unified
    memory stays near `peak/active ~= 1.01x` instead of doubling via whole-graph CoW.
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
        base_lr = float(learning_rate(1)) if callable(learning_rate) else float(learning_rate)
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

    def _current_lr(self, step: int) -> float:
        if callable(self._lr_source):
            return float(self._lr_source(step))
        return float(self._lr_source)

    def _step_zipsr_param(
        self,
        name: str,
        p: Any,
        g: Any,
        idx_t: int,
        scalars: StepScalars,
    ) -> Any:
        mx, _, _ = _import_mlx_utils()
        is_first = name not in self.q_state
        seed = (self.config.seed ^ ((idx_t + 1) * 0x9E3779B9)) & 0xFFFFFFFF
        out = launch_adamw_block128(
            p.reshape((-1,)).view(mx.uint16),
            g.reshape((-1,)).astype(mx.float32),
            self._acquire_q_state(name, int(p.size), mx),
            numel=int(p.size),
            scalars=scalars,
            seed=seed,
            step=self.step_num,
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
        w32 = w32 * sc.decay_host - sc.lr * (m32 * sc.inv_bc1) / (
            mx.sqrt(v32) * sc.inv_sqrt_bc2 + sc.eps
        )
        p_new = w32.astype(p.dtype)
        mx.eval(p_new, w32, m32, v32)
        self.fp32_state[name] = (w32, m32, v32)
        return p_new

    def _update_single(
        self, idx_t: int, name: str, p: Any, g: Any, sc: StepScalars, mx: Any
    ) -> Any:
        if is_fp32_island(name, tuple(p.shape)) or (p.dtype != mx.bfloat16):
            return self._step_fp32_param(name, p, g, sc)
        return self._step_zipsr_param(name, p, g, idx_t, sc)

    def _apply_tree(
        self, flat_p: dict[str, Any], flat_g: dict[str, Any], sc: StepScalars, mx: Any
    ) -> list[tuple[str, Any]]:
        return [
            (name, self._update_single(idx_t, name, flat_p.pop(name), g, sc, mx))
            for idx_t, name in enumerate(list(flat_p.keys()))
            if (g := flat_g.pop(name, None)) is not None
        ]

    def step_model(self, model: Any, grads: Any, *, lr: float | None = None) -> float:
        """Apply one optimizer step across all trainable parameters with chunked mx.eval."""
        mx, tree_flatten, tree_unflatten = _import_mlx_utils()
        self.step_num += 1
        lr_t = self._current_lr(self.step_num) if lr is None else float(lr)
        sc = compute_step_scalars(self.config, self.step_num, lr_override=lr_t)
        model.update(
            tree_unflatten(
                self._apply_tree(
                    dict(tree_flatten(model.trainable_parameters())),
                    dict(tree_flatten(grads)),
                    sc,
                    mx,
                )
            )
        )
        mx.eval(model.parameters())
        return lr_t

    def memory_summary(self) -> dict[str, int]:
        """Return parameter and tensor counts partitioned by 4-bit trunk vs FP32 island."""
        return {
            "zipsr_tensors": self.zipsr_tensors,
            "zipsr_params": self.zipsr_params,
            "fp32_island_tensors": self.fp32_tensors,
            "fp32_island_params": self.fp32_params,
        }
