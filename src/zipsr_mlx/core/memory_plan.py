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
"""Pure Layer-0 static memory planner aligned to 16 KiB Apple Silicon pages (zero mlx)."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import Any

from .arch_tokens import MUON_EXCLUDED_SEGMENTS, MUON_EXCLUDED_SUFFIXES
from .policy import (
    ZipSRConfig,
    _is_conv_3d_path,
    _is_final_output_head,
    _is_moe_protected_param,
    _segment_matches,
    is_fp32_island,
    should_use_emb_rowv,
)

APPLE_SILICON_PAGE_BYTES: int = 16384
MAX_MOE_SCRATCH_BYTES: int = 64 * 1024 * 1024
_MOE_ROUTER_SEGMENTS: frozenset[str] = frozenset({"router", "shared_expert_gate", "gate"})
_DTYPE_BYTES: dict[str, int] = {"bfloat16": 2, "bf16": 2, "float32": 4, "fp32": 4}
_VALID_MODES: tuple[str, ...] = ("isolated_step", "p1a", "p1b")


def align_16k(nbytes: int) -> int:
    """Round a non-negative byte count up to the next 16,384-byte Apple Silicon page."""
    if nbytes <= 0:
        return 0
    page = APPLE_SILICON_PAGE_BYTES
    return ((int(nbytes) + page - 1) // page) * page


def _is_muon_2d(name: str, shape: tuple[int, ...]) -> bool:
    if len(shape) != 2 or shape[0] <= 1 or shape[1] <= 1:
        return False
    segs = name.lower().split(".")
    if _is_final_output_head(segs) or _is_moe_protected_param(segs, shape):
        return False
    if _is_conv_3d_path(segs):
        return False
    return not any(
        _segment_matches(s, MUON_EXCLUDED_SEGMENTS, MUON_EXCLUDED_SUFFIXES) for s in segs
    )


def _is_muon_3d(name: str, shape: tuple[int, ...]) -> bool:
    if len(shape) != 3 or shape[0] <= 0 or shape[1] <= 1 or shape[2] <= 1:
        return False
    segs = name.lower().split(".")
    if _is_final_output_head(segs) or _is_conv_3d_path(segs):
        return False
    if any(_segment_matches(s, MUON_EXCLUDED_SEGMENTS, MUON_EXCLUDED_SUFFIXES) for s in segs):
        return False
    return not any(_segment_matches(s, _MOE_ROUTER_SEGMENTS, ("_router", "_gate")) for s in segs)


def _resolve_moe_chunk(sh: tuple[int, int, int]) -> tuple[int, int]:
    e_dim, m_dim, n_dim = int(sh[0]), int(sh[1]), int(sh[2])
    per_exp = math.ceil(1.25 * (7 * m_dim * n_dim + 6 * min(m_dim, n_dim) ** 2))
    active_b = e_dim * (m_dim * n_dim * 3 + m_dim * ((n_dim + 127) // 128))
    raw_cap = min(
        max(1, min(int(0.28 * active_b), MAX_MOE_SCRATCH_BYTES) // max(1, per_exp)),
        min(e_dim, 32),
    )
    k = 1
    while (k << 1) <= raw_cap:
        k <<= 1
    if m_dim * n_dim <= 512 * 512 and e_dim >= 16:
        k = max(k, min(e_dim // 8, 16))
    chunk_k = min(e_dim, k)
    return chunk_k, min(MAX_MOE_SCRATCH_BYTES, chunk_k * per_exp)


def _muon_3d_state_bytes(sh: tuple[int, int, int], lazy_experts: bool) -> tuple[int, int]:
    s_b = align_16k(math.prod(sh)) + align_16k(sh[0] * sh[1] * ((sh[2] + 127) // 128))
    if lazy_experts:
        s_b += align_16k(4 * sh[0])
    return s_b, align_16k(_resolve_moe_chunk(sh)[1])


def _emb_rowv_state_bytes(sh: tuple[int, ...], mode: str) -> int:
    s_b = align_16k(4 * sh[0]) + align_16k(sh[0] * sh[1])
    s_b += align_16k(4 * sh[0] * ((sh[1] + 127) // 128))
    return s_b + (align_16k(4 * sh[0]) if mode == "lazy_row_v_int8_m" else 0)


def _param_bytes(
    name: str,
    sh: tuple[int, ...],
    opts: tuple[int, str, ZipSRConfig, bool, bool],
) -> tuple[str, int, int, int]:
    dtype_b, optimizer, cfg, use_normuon, lazy_experts = opts
    numel = math.prod(sh)
    w_b = align_16k(dtype_b * numel)
    if optimizer == "muon" and _is_muon_3d(name, sh):
        s_b, scr = _muon_3d_state_bytes((sh[0], sh[1], sh[2]), lazy_experts)
        return "muon_3d", w_b, s_b, scr
    if optimizer == "muon" and _is_muon_2d(name, sh):
        s_b = align_16k(numel) + align_16k(sh[0] * ((sh[1] + 127) // 128))
        return "muon_2d", w_b, s_b + (align_16k(4 * sh[0]) if use_normuon else 0), 0
    if should_use_emb_rowv(name, sh, cfg):
        return "emb_rowv", w_b, _emb_rowv_state_bytes(sh, cfg.emb_state_mode), 0
    if is_fp32_island(name, sh, block_size=cfg.block_size):
        return "fp32_island", w_b, align_16k(4 * numel) * 3, 0
    s_b = align_16k((numel + 1) // 2) * 2 + align_16k(4 * ((numel + 127) // 128)) * 2
    return "adamw_4bit", w_b, s_b, 0


def _infer_layer_grad_bytes(items: list[tuple[str, int]]) -> int:
    by_prefix: dict[str, int] = {}
    for name, g_b in items:
        key = name.split(".", 1)[0].split("_", 1)[0]
        by_prefix[key] = by_prefix.get(key, 0) + g_b
    return max(by_prefix.values(), default=0)


def _estimate_mode_peak(
    mode: str,
    persist: int,
    grad_b: int,
    moe_scr: int,
    act_b: int,
    ce_b: int,
) -> tuple[int, int]:
    if mode == "isolated_step":
        base = persist + grad_b
        scr = align_16k(max(moe_scr, int(0.015 * base) + 8 * 1024 * 1024))
        return scr, base + scr
    tile_b = max(moe_scr, ce_b)
    pad = 0.02 * (persist + grad_b)
    scr = align_16k(tile_b + int(pad) + 16 * 1024 * 1024)
    return scr, persist + grad_b + act_b + scr


@dataclasses.dataclass(frozen=True)
class MemoryPlan:
    """Static memory plan separating exact persistent bytes from estimated peak bytes."""

    optimizer: str
    trainer_mode: str
    emb_state_mode: str
    total_params: int
    weight_bytes_exact: int
    optimizer_state_bytes_exact: int
    persistent_bytes_exact: int
    grad_bytes_exact: int
    moe_scratch_bytes: int
    ce_tile_bytes: int
    scratch_bytes_estimated: int
    peak_bytes_estimated: int
    p1a_peak_bytes_estimated: int
    p1b_peak_bytes_estimated: int
    recommended_regime: str
    budget_bytes: int | None
    fits_budget: bool | None
    headroom_bytes: int | None
    bucket_params: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary with both bytes and GiB views."""
        gib = float(1024**3)
        raw = dataclasses.asdict(self)
        raw["persistent_gib_exact"] = round(self.persistent_bytes_exact / gib, 4)
        raw["peak_gib_estimated"] = round(self.peak_bytes_estimated / gib, 4)
        raw["p1a_peak_gib_estimated"] = round(self.p1a_peak_bytes_estimated / gib, 4)
        raw["p1b_peak_gib_estimated"] = round(self.p1b_peak_bytes_estimated / gib, 4)
        return raw


def _recommend_regime(
    mode: str, p1a_pk: int, p1b_pk: int, pk_sel: int, budget_bytes: int | None
) -> tuple[str, bool | None, int | None]:
    if budget_bytes is None:
        return ("isolated_step" if mode == "isolated_step" else "p1a"), None, None
    fits = pk_sel <= budget_bytes
    if mode == "isolated_step":
        return ("isolated_step" if fits else "exceeds_budget"), fits, budget_bytes - pk_sel
    if p1a_pk <= budget_bytes:
        return "p1a", fits, budget_bytes - pk_sel
    if p1b_pk <= budget_bytes:
        return "p1b", fits, budget_bytes - pk_sel
    return "exceeds_budget", False, budget_bytes - pk_sel


def _classify_all_params(
    param_shapes: Sequence[tuple[str, tuple[int, ...]]],
    opts: tuple[int, str, ZipSRConfig, bool, bool],
) -> tuple[int, int, int, int, dict[str, int], list[tuple[str, int]]]:
    t = [0, 0, 0, 0]  # n_tot, w_tot, s_tot, moe_max
    buckets: dict[str, int] = {}
    grad_items: list[tuple[str, int]] = []
    for name, raw_sh in param_shapes:
        sh = tuple(int(d) for d in raw_sh)
        res = _param_bytes(name, sh, opts)
        t[0], t[1], t[2], t[3] = (
            t[0] + math.prod(sh),
            t[1] + res[1],
            t[2] + res[2],
            max(t[3], res[3]),
        )
        buckets[res[0]] = buckets.get(res[0], 0) + math.prod(sh)
        grad_items.append((name, align_16k(opts[0] * math.prod(sh))))
    return t[0], t[1], t[2], t[3], buckets, grad_items


def _compute_peaks(
    mode: str,
    persist: int,
    grad_b: int,
    layer_g: int,
    moe_max: int,
    act_spec: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    seq_len, hidden_size, num_layers, ce_b = act_spec
    act_p1a = align_16k(int(seq_len) * int(hidden_size) * max(1, int(num_layers)) * 16)
    act_p1b = align_16k(int(seq_len) * int(hidden_size) * max(1, int(num_layers)) * 2)
    p1a_pk = _estimate_mode_peak("p1a", persist, grad_b, moe_max, act_p1a, ce_b)[1]
    p1b_pk = _estimate_mode_peak("p1b", persist, layer_g, moe_max, act_p1b, ce_b)[1]
    if mode == "isolated_step":
        scr, pk = _estimate_mode_peak(mode, persist, grad_b, moe_max, 0, ce_b)
    elif mode == "p1b":
        scr, pk = _estimate_mode_peak(mode, persist, layer_g, moe_max, act_p1b, ce_b)
    else:
        scr, pk = _estimate_mode_peak(mode, persist, grad_b, moe_max, act_p1a, ce_b)
    return scr, pk, p1a_pk, p1b_pk


def _validate_plan_args(optimizer: str, trainer_mode: str, compute_dtype: str) -> int:
    if optimizer not in ("adamw", "muon"):
        raise ValueError(f"Unsupported optimizer {optimizer!r}; expected 'adamw' or 'muon'.")
    if trainer_mode not in _VALID_MODES:
        raise ValueError(f"Unsupported trainer_mode {trainer_mode!r}; expected {_VALID_MODES}.")
    dt_key = compute_dtype.lower()
    if dt_key not in _DTYPE_BYTES:
        raise ValueError(f"Unsupported compute_dtype {compute_dtype!r}.")
    return _DTYPE_BYTES[dt_key]


def plan_memory(
    param_shapes: Sequence[tuple[str, tuple[int, ...]]],
    *,
    optimizer: str = "adamw",
    compute_dtype: str = "bfloat16",
    emb_state_mode: str = "fp32",
    emb_rowv_min_vocab: int = 32000,
    trainer_mode: str = "isolated_step",
    budget_bytes: int | None = None,
    use_normuon: bool = False,
    lazy_experts: bool = False,
    seq_len: int = 0,
    hidden_size: int = 0,
    num_layers: int = 0,
    ce_chunk_tokens: int = 128,
    ce_vocab_tile: int = 32768,
) -> MemoryPlan:
    """Compute exact 16 KiB-aligned persistent bytes and estimated peak bytes (zero mlx)."""
    dtype_b = _validate_plan_args(optimizer, trainer_mode, compute_dtype)
    cfg = ZipSRConfig(emb_state_mode=emb_state_mode, emb_rowv_min_vocab=emb_rowv_min_vocab)
    cls_res = _classify_all_params(
        param_shapes, (dtype_b, optimizer, cfg, use_normuon, lazy_experts)
    )
    persist = cls_res[1] + cls_res[2]
    grad_b = sum(g for _, g in cls_res[5])
    ce_b = align_16k(int(ce_chunk_tokens) * int(ce_vocab_tile) * 8) if seq_len > 0 else 0
    peaks = _compute_peaks(
        trainer_mode, persist, grad_b, _infer_layer_grad_bytes(cls_res[5]),
        cls_res[3], (seq_len, hidden_size, num_layers, ce_b),
    )  # fmt: skip
    rec = _recommend_regime(trainer_mode, peaks[2], peaks[3], peaks[1], budget_bytes)
    return MemoryPlan(
        optimizer=optimizer, trainer_mode=trainer_mode, emb_state_mode=emb_state_mode,
        total_params=cls_res[0], weight_bytes_exact=cls_res[1],
        optimizer_state_bytes_exact=cls_res[2], persistent_bytes_exact=persist,
        grad_bytes_exact=grad_b, moe_scratch_bytes=cls_res[3], ce_tile_bytes=ce_b,
        scratch_bytes_estimated=peaks[0], peak_bytes_estimated=peaks[1],
        p1a_peak_bytes_estimated=peaks[2], p1b_peak_bytes_estimated=peaks[3],
        recommended_regime=rec[0], budget_bytes=budget_bytes, fits_budget=rec[1],
        headroom_bytes=rec[2], bucket_params=cls_res[4],
    )  # fmt: skip
