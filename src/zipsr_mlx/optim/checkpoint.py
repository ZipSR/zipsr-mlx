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
"""Fail-closed Schema v1 checkpoint state_dict/load_state_dict for ZipSRAdamW (zero pickle)."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

SCHEMA_VERSION = 1
CHECKPOINT_FORMAT = "zipsr_mlx_adamw_v1"
_Q_SUFFIXES: tuple[str, ...] = ("mq", "ms", "vq", "vs")
_FP32_SUFFIXES: tuple[str, ...] = ("w32", "m32", "v32")
_STRICT_CONFIG_KEYS: tuple[str, ...] = (
    "block_size",
    "use_cautious",
    "m_nf4_sr",
    "n_rounds",
    "seed",
    "cautious_max_scale",
)


def _is_array_like(val: Any, mx: Any) -> bool:
    arr_cls = getattr(mx, "array", None)
    if isinstance(arr_cls, type):
        return isinstance(val, arr_cls)
    return hasattr(val, "shape") and hasattr(val, "dtype") and hasattr(val, "size")


def export_state_dict(opt: Any, mx: Any) -> dict[str, Any]:
    """Export pure-JSON metadata + flat tensor dict (safetensors-ready, zero pickle)."""
    q_keys = sorted(opt.q_state.keys())
    fp32_keys = sorted(opt.fp32_state.keys())
    tensors: dict[str, Any] = {}
    for name in q_keys:
        for sfx, arr in zip(_Q_SUFFIXES, opt.q_state[name]):
            tensors[f"q.{name}.{sfx}"] = arr
    for name in fp32_keys:
        for sfx, arr in zip(_FP32_SUFFIXES, opt.fp32_state[name]):
            tensors[f"fp32.{name}.{sfx}"] = arr
    if tensors:
        mx.eval(*tensors.values())
    meta: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "format": CHECKPOINT_FORMAT,
        "step_num": int(opt.step_num),
        "last_lr": float(opt._last_lr),
        "config": dataclasses.asdict(opt.config),
        "q_keys": q_keys,
        "fp32_keys": fp32_keys,
        "shapes": {k: [int(d) for d in arr.shape] for k, arr in tensors.items()},
        "dtypes": {k: str(arr.dtype) for k, arr in tensors.items()},
    }
    return {"meta": meta, "tensors": tensors}


def _validate_meta_header(meta: Any, opt_cfg: Any, *, strict_config: bool) -> tuple[int, float]:
    if not isinstance(meta, dict):
        raise ValueError("state['meta'] must be a dict")
    sv = meta.get("schema_version")
    if isinstance(sv, bool) or sv != SCHEMA_VERSION:
        raise ValueError(f"Unsupported checkpoint schema_version: {sv!r}")
    if meta.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"Unsupported checkpoint format: {meta.get('format')!r}")
    step_num = meta.get("step_num")
    if isinstance(step_num, bool) or not isinstance(step_num, int) or step_num < 0:
        raise ValueError(f"Invalid step_num in checkpoint: {step_num!r}")
    last_lr = meta.get("last_lr")
    if isinstance(last_lr, bool) or not isinstance(last_lr, (int, float)):
        raise ValueError(f"Invalid last_lr in checkpoint: {last_lr!r}")
    lr_f = float(last_lr)
    if not (math.isfinite(lr_f) and lr_f >= 0.0):
        raise ValueError(f"Non-finite or negative last_lr in checkpoint: {last_lr!r}")
    if strict_config:
        _validate_strict_config(meta.get("config"), opt_cfg)
    return step_num, lr_f


def _validate_strict_config(cfg_meta: Any, opt_cfg: Any) -> None:
    if not isinstance(cfg_meta, dict):
        raise ValueError("state['meta']['config'] must be a dict")
    cur_cfg = dataclasses.asdict(opt_cfg)
    for field in _STRICT_CONFIG_KEYS:
        if field not in cfg_meta or cfg_meta[field] != cur_cfg[field]:
            raise ValueError(
                f"Checkpoint config mismatch for {field!r}: "
                f"saved={cfg_meta.get(field)!r} != current={cur_cfg[field]!r}"
            )


def _validate_key_lists(meta: dict[str, Any]) -> tuple[list[str], list[str], set[str]]:
    q_keys = meta.get("q_keys")
    fp32_keys = meta.get("fp32_keys")
    if not isinstance(q_keys, list) or not isinstance(fp32_keys, list):
        raise ValueError("meta['q_keys'] and meta['fp32_keys'] must be lists")
    if any(not isinstance(k, str) or not k for k in (*q_keys, *fp32_keys)):
        raise ValueError("All q_keys and fp32_keys entries must be non-empty strings")
    q_set, f_set = set(q_keys), set(fp32_keys)
    if len(q_set) != len(q_keys) or len(f_set) != len(fp32_keys) or (q_set & f_set):
        raise ValueError("Duplicate or overlapping keys between q_keys and fp32_keys")
    expected = {f"q.{n}.{s}" for n in q_keys for s in _Q_SUFFIXES} | {
        f"fp32.{n}.{s}" for n in fp32_keys for s in _FP32_SUFFIXES
    }
    return q_keys, fp32_keys, expected


def _validate_tensor_meta(
    tkey: str, arr: Any, shapes: dict[str, Any], dtypes: dict[str, Any], mx: Any
) -> None:
    if not _is_array_like(arr, mx):
        raise ValueError(f"Checkpoint tensor {tkey!r} is not an MLX array: {type(arr).__name__}")
    if shapes.get(tkey) != [int(d) for d in arr.shape]:
        raise ValueError(f"Shape mismatch for {tkey!r}: {arr.shape} != {shapes.get(tkey)}")
    if dtypes.get(tkey) != str(arr.dtype):
        raise ValueError(f"Dtype mismatch for {tkey!r}: {arr.dtype} != {dtypes.get(tkey)}")


def _build_q_state(
    q_keys: list[str], tensors: dict[str, Any], mx: Any
) -> tuple[dict[str, tuple[Any, Any, Any, Any]], int]:
    out: dict[str, tuple[Any, Any, Any, Any]] = {}
    total_params = 0
    for name in q_keys:
        mq, ms, vq, vs = (tensors[f"q.{name}.{s}"] for s in _Q_SUFFIXES)
        if mq.dtype != mx.uint8 or vq.dtype != mx.uint8:
            raise ValueError(f"Expected uint8 packed state for {name!r}")
        if ms.dtype != mx.float32 or vs.dtype != mx.float32:
            raise ValueError(f"Expected float32 scales for {name!r}")
        if len(mq.shape) != 1 or mq.size <= 0 or (mq.size % 64) != 0 or mq.shape != vq.shape:
            raise ValueError(f"Invalid packed 4-bit shape for {name!r}: {mq.shape} vs {vq.shape}")
        if ms.shape != (mq.size // 64,) or vs.shape != (mq.size // 64,):
            raise ValueError(f"Invalid scale shape for {name!r}: {ms.shape} vs {vs.shape}")
        out[name] = (mq, ms, vq, vs)
        total_params += int(mq.size) * 2
    return out, total_params


def _build_fp32_state(
    fp32_keys: list[str], tensors: dict[str, Any], mx: Any
) -> tuple[dict[str, tuple[Any, Any, Any]], int]:
    out: dict[str, tuple[Any, Any, Any]] = {}
    total_params = 0
    for name in fp32_keys:
        w32, m32, v32 = (tensors[f"fp32.{name}.{s}"] for s in _FP32_SUFFIXES)
        if w32.dtype != mx.float32 or m32.dtype != mx.float32 or v32.dtype != mx.float32:
            raise ValueError(f"Expected float32 tensors for FP32 island {name!r}")
        if w32.size <= 0 or w32.shape != m32.shape or w32.shape != v32.shape:
            raise ValueError(f"Mismatched or empty FP32 state shapes for {name!r}")
        out[name] = (w32, m32, v32)
        total_params += int(w32.size)
    return out, total_params


def _validate_and_unpack(
    opt: Any, state: dict[str, Any], mx: Any, *, strict_config: bool
) -> tuple[
    int,
    float,
    dict[str, tuple[Any, Any, Any, Any]],
    int,
    dict[str, tuple[Any, Any, Any]],
    int,
]:
    if not isinstance(state, dict) or set(state.keys()) != {"meta", "tensors"}:
        raise ValueError("Checkpoint state must be a dict with exact keys {'meta', 'tensors'}")
    meta, tensors = state["meta"], state["tensors"]
    if not isinstance(tensors, dict):
        raise ValueError("state['tensors'] must be a dict")
    step_num, last_lr = _validate_meta_header(meta, opt.config, strict_config=strict_config)
    q_keys, fp32_keys, expected = _validate_key_lists(meta)
    if set(tensors.keys()) != expected:
        raise ValueError("Checkpoint tensor keys do not match meta['q_keys']/meta['fp32_keys']")
    _validate_all_tensors(expected, tensors, meta, mx)
    return (
        step_num,
        last_lr,
        *_build_q_state(q_keys, tensors, mx),
        *_build_fp32_state(fp32_keys, tensors, mx),
    )


def _validate_all_tensors(
    expected: set[str], tensors: dict[str, Any], meta: dict[str, Any], mx: Any
) -> None:
    shapes, dtypes = meta.get("shapes"), meta.get("dtypes")
    if not isinstance(shapes, dict) or not isinstance(dtypes, dict):
        raise ValueError("meta['shapes'] and meta['dtypes'] must be dicts")
    for tkey in sorted(expected):
        _validate_tensor_meta(tkey, tensors[tkey], shapes, dtypes, mx)


def import_state_dict(
    opt: Any, state: dict[str, Any], mx: Any, *, strict_config: bool = True
) -> None:
    """Validate Schema v1 checkpoint fail-closed and atomically replace optimizer state."""
    unpacked = _validate_and_unpack(opt, state, mx, strict_config=strict_config)
    opt.step_num, opt._last_lr = unpacked[0], unpacked[1]
    opt.q_state, opt.zipsr_params = unpacked[2], unpacked[3]
    opt.fp32_state, opt.fp32_params = unpacked[4], unpacked[5]
    opt.zipsr_tensors = len(opt.q_state)
    opt.fp32_tensors = len(opt.fp32_state)
