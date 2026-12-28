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
"""Pure NumPy/CPU oracle for 3D MoE O(1) lazy decay (zero-drift sparse Muon)."""

from __future__ import annotations

import math

import numpy as np

from .constants import bf16_u16_to_fp32_np, fp32_to_bf16_sr_u16_np, philox4x32_np

BETA_EFF_MIN_THRESHOLD: float = 1e-9


def compute_muon_w_sat(beta: float) -> int:
    """Return smallest step gap W_sat where beta**W_sat < 1e-9 (404 for beta=0.95)."""
    b = float(beta)
    if not (0.0 <= b < 1.0):
        raise ValueError(f"momentum beta must lie in [0, 1), got {beta}")
    if b <= 0.0:
        return 1
    return max(1, int(math.ceil(math.log(BETA_EFF_MIN_THRESHOLD) / math.log(b))))


class MoeLazyDecaySchedule:
    """CPU float64 prefix log-WD schedule for 3D MoE O(1) lazy decay.

    Semantics are strictly zero-drift sparse Muon (`inactive_wd_only`): sleeping
    experts accumulate exact decoupled weight decay via `log1p(-lr * wd)` prefix
    sums without applying stale scale-invariant orthogonalization steps.
    """

    def __init__(
        self,
        *,
        momentum: float = 0.95,
        weight_decay: float = 0.0,
        w_sat: int | None = None,
    ) -> None:
        b = float(momentum)
        wd = float(weight_decay)
        if not (0.0 <= b < 1.0):
            raise ValueError(f"momentum must lie in [0, 1), got {momentum}")
        if not (math.isfinite(wd) and wd >= 0.0):
            raise ValueError(f"weight_decay must be finite >= 0, got {weight_decay}")
        self.beta = b
        self.wd = wd
        self.w_sat = compute_muon_w_sat(b) if w_sat is None else int(w_sat)
        if self.w_sat < 1:
            raise ValueError(f"w_sat must be >= 1, got {self.w_sat}")
        self.l_wd: list[float] = [0.0]
        self.lr_hist: list[float] = [0.0]
        self.step_count: int = 0

    def advance_step(self, lr: float) -> int:
        """Record step `t = step_count + 1` with scalar `lr` in O(1) float64 ops."""
        lr_f = float(lr)
        if not (math.isfinite(lr_f) and lr_f >= 0.0):
            raise ValueError(f"MoeLazyDecaySchedule lr must be finite >= 0, got {lr}")
        if lr_f * self.wd >= 1.0:
            raise ValueError(f"lr * weight_decay must be < 1.0 for log1p, got {lr_f * self.wd}")
        t = self.step_count + 1
        self.lr_hist.append(lr_f)
        self.l_wd.append(self.l_wd[-1] + math.log1p(-lr_f * self.wd))
        self.step_count = t
        return t

    def d_wd_factor(self, s: int, t_end: int) -> float:
        """Return exact float64 decoupled weight-decay factor over `(s, t_end]`."""
        if s < 0 or t_end > self.step_count:
            raise ValueError(f"Invalid step interval ({s}, {t_end}] for step={self.step_count}")
        if t_end <= s or self.wd == 0.0:
            return 1.0
        return math.exp(self.l_wd[t_end] - self.l_wd[s])

    def beta_eff_factor(self, s: int, t_step: int) -> float:
        """Return decayed momentum multiplier beta**(t_step - s), zeroing s==0 or <1e-9."""
        if s <= 0 or self.beta <= 0.0 or t_step <= s:
            return 0.0
        dt = t_step - s
        if dt >= self.w_sat:
            return 0.0
        val = self.beta**dt
        return 0.0 if val < BETA_EFF_MIN_THRESHOLD else float(val)

    def build_step_tables_np(self, t_step: int) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized float32 lookup tables `(d_wd_tbl, beta_tbl)` for active step `t_step`."""
        t = int(t_step)
        if t < 1 or t > self.step_count:
            raise ValueError(f"t_step={t} out of range [1, {self.step_count}]")
        n = t + 1
        if self.wd == 0.0:
            d_wd = np.ones(n, dtype=np.float32)
        else:
            l_arr = np.asarray(self.l_wd[:n], dtype=np.float64)
            d_wd = np.exp(l_arr[t - 1] - l_arr).astype(np.float32)
            d_wd[t] = np.float32(1.0)
        beta_tbl = np.zeros(n, dtype=np.float32)
        if self.beta > 0.0 and t > 1:
            s_idx = np.arange(1, t, dtype=np.int64)
            dt = t - s_idx
            vals = np.power(self.beta, dt.astype(np.float64))
            keep = (dt < self.w_sat) & (vals >= BETA_EFF_MIN_THRESHOLD)
            beta_tbl[1:t] = np.where(keep, vals, 0.0).astype(np.float32)
        return d_wd, beta_tbl

    def build_flush_tables_np(self, target_step: int) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized float32 lookup tables `(d_wd_tbl, beta_tbl)` for flush at `target_step`."""
        t = int(target_step)
        if t < 0 or t > self.step_count:
            raise ValueError(f"target_step={t} out of range [0, {self.step_count}]")
        n = t + 1
        if self.wd == 0.0 or t == 0:
            d_wd = np.ones(n, dtype=np.float32)
        else:
            l_arr = np.asarray(self.l_wd[:n], dtype=np.float64)
            d_wd = np.exp(l_arr[t] - l_arr).astype(np.float32)
            d_wd[t] = np.float32(1.0)
        beta_tbl = np.full(n, -1.0, dtype=np.float32)
        if self.beta > 0.0 and t > 1:
            s_idx = np.arange(1, t, dtype=np.int64)
            dt = t - s_idx
            vals = np.power(self.beta, dt.astype(np.float64))
            keep = (dt < self.w_sat) & (vals >= BETA_EFF_MIN_THRESHOLD)
            beta_tbl[1:t] = np.where(keep, vals, 0.0).astype(np.float32)
        elif t > 1:
            beta_tbl[1:t] = np.float32(0.0)
        return d_wd, beta_tbl


def _apply_bf16_sr_expert(
    w_ideal: np.ndarray,
    expert_id: int,
    seed: int,
    step_bc: int,
    n_rounds: int,
) -> np.ndarray:
    flat = w_ideal.astype(np.float32).reshape(-1)
    gid = np.int64(expert_id) * flat.size + np.arange(flat.size, dtype=np.int64)
    r0 = philox4x32_np(seed, gid, step_counter=step_bc, n_rounds=n_rounds)[0]
    r16 = (r0 & np.uint32(0xFFFF)).astype(np.uint32)
    return fp32_to_bf16_sr_u16_np(flat, r16).reshape(w_ideal.shape)


def _writeback_lazy_cpu(
    p_u16: np.ndarray,
    o_cur: np.ndarray,
    d_wd: np.float32,
    decay: np.float32,
    eff_lr: float,
    use_cwd: bool,
) -> np.ndarray:
    p_awake = bf16_u16_to_fp32_np(p_u16) * d_wd
    o_f = o_cur.astype(np.float32)
    eff_d = np.where((p_awake * o_f) > 0.0, decay, np.float32(1.0)) if use_cwd else decay
    return p_awake * eff_d - np.float32(eff_lr) * o_f


def step_muon_moe_lazy_expert_cpu_ref(
    p_u16: np.ndarray,
    m_prev: np.ndarray,
    g_cur: np.ndarray,
    o_cur: np.ndarray,
    *,
    last_step: int,
    cur_step: int,
    schedule: MoeLazyDecaySchedule,
    eff_lr: float,
    expert_id: int,
    seed: int = 42,
    n_rounds: int = 7,
    nesterov: bool = True,
    use_cwd: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reference CPU lazy transition for one active 3D MoE expert at step `cur_step`."""
    d_wd = np.float32(schedule.d_wd_factor(last_step, cur_step - 1))
    b_eff = np.float32(schedule.beta_eff_factor(last_step, cur_step))
    g_f = g_cur.astype(np.float32)
    one_m_b = np.float32(1.0 - schedule.beta)
    m_new = (b_eff * m_prev.astype(np.float32) + one_m_b * g_f).astype(np.float32)
    upd = (
        (one_m_b * g_f + np.float32(schedule.beta) * m_new).astype(np.float32)
        if nesterov
        else m_new
    )
    decay = np.float32(1.0 - schedule.lr_hist[cur_step] * schedule.wd)
    w_ideal = _writeback_lazy_cpu(p_u16, o_cur, d_wd, decay, eff_lr, use_cwd)
    return _apply_bf16_sr_expert(w_ideal, expert_id, seed, cur_step, n_rounds), m_new, upd


def flush_muon_moe_lazy_expert_cpu_ref(
    p_u16: np.ndarray,
    m_prev: np.ndarray,
    *,
    last_step: int,
    target_step: int,
    schedule: MoeLazyDecaySchedule,
    expert_id: int,
    seed: int = 42,
    n_rounds: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference CPU flush catching up one sleeping expert to `target_step` (single WD)."""
    if last_step >= target_step:
        return np.array(p_u16, dtype=np.uint16, copy=True), np.array(m_prev, np.float32, copy=True)
    d_wd = np.float32(schedule.d_wd_factor(last_step, target_step))
    b_eff = np.float32(schedule.beta_eff_factor(last_step, target_step))
    p_out = p_u16
    if schedule.wd > 0.0:
        w_ideal = bf16_u16_to_fp32_np(p_u16) * d_wd
        p_out = _apply_bf16_sr_expert(w_ideal, expert_id, seed, target_step, n_rounds)
    else:
        p_out = np.array(p_u16, dtype=np.uint16, copy=True)
    m_out = (b_eff * m_prev.astype(np.float32)).astype(np.float32) if last_step > 0 else m_prev
    return p_out, np.array(m_out, dtype=np.float32, copy=True)
