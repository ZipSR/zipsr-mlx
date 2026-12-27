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
"""Fail-closed Schema v1/v2 checkpoint state_dict/load_state_dict for ZipSRAdamW (zero pickle)."""

from __future__ import annotations

import dataclasses
import math
import re
from typing import Any

import numpy as np

SCHEMA_VERSION = 1
SCHEMA_VERSION_V2 = 2
SUPPORTED_SCHEMA_VERSIONS: tuple[int, ...] = (SCHEMA_VERSION, SCHEMA_VERSION_V2)
CHECKPOINT_FORMAT = "zipsr_mlx_adamw_v1"
CHECKPOINT_FORMAT_V2 = "zipsr_mlx_adamw_v2"
EMB_ROWV_BLOCK_C = 128
_FORMAT_BY_SCHEMA: dict[int, str] = {
    SCHEMA_VERSION: CHECKPOINT_FORMAT,
    SCHEMA_VERSION_V2: CHECKPOINT_FORMAT_V2,
}
_Q_SUFFIXES: tuple[str, ...] = ("mq", "ms", "vq", "vs")
_FP32_SUFFIXES: tuple[str, ...] = ("w32", "m32", "v32")
_EMB_ROWV_SUFFIXES: tuple[str, ...] = ("v_row", "m_q_i8", "m_scale_i8")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_STRICT_CONFIG_KEYS: tuple[str, ...] = (
    "block_size",
    "use_cautious",
    "m_nf4_sr",
    "n_rounds",
    "seed",
    "cautious_max_scale",
)
_V2_OPT_CONFIG_DEFAULTS: dict[str, Any] = {
    "emb_state_mode": "fp32",
    "emb_rowv_min_vocab": 32000,
}


def _validate_base_weights_sha256(raw: Any) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or _SHA256_RE.match(raw) is None:
        raise ValueError(
            f"Invalid base_weights_sha256: expected 64-hex string or None, got {raw!r}"
        )
    return raw.lower()


def _is_array_like(val: Any, mx: Any) -> bool:
    if isinstance(val, np.ndarray):
        return True
    arr_cls = getattr(mx, "array", None)
    if isinstance(arr_cls, type):
        return isinstance(val, arr_cls)
    return hasattr(val, "shape") and hasattr(val, "dtype") and hasattr(val, "size")


def _to_mx_array(val: Any, mx: Any) -> Any:
    if isinstance(val, np.ndarray):
        return mx.array(val)
    return val


def _pack_tensors(
    opt: Any, q_keys: list[str], fp32_keys: list[str], emb_keys: list[str]
) -> dict[str, Any]:
    tensors: dict[str, Any] = {}
    for name in q_keys:
        for sfx, arr in zip(_Q_SUFFIXES, opt.q_state[name], strict=True):
            tensors[f"q.{name}.{sfx}"] = arr
    for name in fp32_keys:
        for sfx, arr in zip(_FP32_SUFFIXES, opt.fp32_state[name], strict=True):
            tensors[f"fp32.{name}.{sfx}"] = arr
    emb_map = getattr(opt, "emb_rowv_state", {})
    for name in emb_keys:
        for sfx, arr in zip(_EMB_ROWV_SUFFIXES, emb_map[name], strict=True):
            tensors[f"emb_rowv.{name}.{sfx}"] = arr
    return tensors


def export_state_dict(
    opt: Any, mx: Any, *, base_weights_sha256: str | None = None
) -> dict[str, Any]:
    """Export pure-JSON metadata + flat tensor dict (Schema v1 or v2, zero pickle)."""
    base_sha = _validate_base_weights_sha256(base_weights_sha256)
    q_keys, fp32_keys = sorted(opt.q_state.keys()), sorted(opt.fp32_state.keys())
    emb_keys = sorted(getattr(opt, "emb_rowv_state", {}).keys())
    tensors = _pack_tensors(opt, q_keys, fp32_keys, emb_keys)
    if tensors:
        mx.eval(*tensors.values())
    use_v2 = (
        bool(emb_keys)
        or (base_sha is not None)
        or (getattr(opt.config, "emb_state_mode", "fp32") != "fp32")
    )
    meta = _build_export_meta(opt, q_keys, fp32_keys, emb_keys, tensors, use_v2, base_sha)
    return {"meta": meta, "tensors": tensors}


def _build_export_meta(
    opt: Any,
    q_keys: list[str],
    fp32_keys: list[str],
    emb_keys: list[str],
    tensors: dict[str, Any],
    use_v2: bool,
    base_sha: str | None,
) -> dict[str, Any]:
    sv = SCHEMA_VERSION_V2 if use_v2 else SCHEMA_VERSION
    meta: dict[str, Any] = {
        "schema_version": sv,
        "format": _FORMAT_BY_SCHEMA[sv],
        "step_num": int(opt.step_num),
        "last_lr": float(opt._last_lr),
        "config": dataclasses.asdict(opt.config),
        "q_keys": q_keys,
        "fp32_keys": fp32_keys,
        "shapes": {k: [int(d) for d in arr.shape] for k, arr in tensors.items()},
        "dtypes": {k: str(arr.dtype) for k, arr in tensors.items()},
    }
    if use_v2:
        meta["emb_rowv_keys"] = emb_keys
        meta["emb_rowv_block_c"] = EMB_ROWV_BLOCK_C
        meta["emb_rowv_sparse_mode"] = "dense"
        meta["base_weights_sha256"] = base_sha
    return meta


def _validate_meta_header(
    meta: Any, opt_cfg: Any, *, strict_config: bool
) -> tuple[int, int, float, str | None]:
    if not isinstance(meta, dict):
        raise ValueError("state['meta'] must be a dict")
    sv = meta.get("schema_version")
    if isinstance(sv, bool) or sv not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(f"Unsupported checkpoint schema_version: {sv!r}")
    if meta.get("format") != _FORMAT_BY_SCHEMA[sv]:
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
    base_sha = _validate_base_weights_sha256(meta.get("base_weights_sha256"))
    if sv == SCHEMA_VERSION_V2:
        blk_c = meta.get("emb_rowv_block_c")
        if isinstance(blk_c, bool) or blk_c != EMB_ROWV_BLOCK_C:
            raise ValueError(f"Unsupported emb_rowv_block_c: {blk_c!r}")
        if meta.get("emb_rowv_sparse_mode") != "dense":
            raise ValueError(
                f"Unsupported emb_rowv_sparse_mode: {meta.get('emb_rowv_sparse_mode')!r}"
            )
    if strict_config:
        _validate_strict_config(meta.get("config"), opt_cfg)
    return sv, step_num, lr_f, base_sha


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
    for field, default_val in _V2_OPT_CONFIG_DEFAULTS.items():
        if field in cur_cfg and cfg_meta.get(field, default_val) != cur_cfg[field]:
            raise ValueError(
                f"Checkpoint config mismatch for {field!r}: "
                f"saved={cfg_meta.get(field, default_val)!r} != current={cur_cfg[field]!r}"
            )


def _expected_tensor_keys(q_keys: list[str], fp32_keys: list[str], emb_keys: list[str]) -> set[str]:
    return (
        {f"q.{n}.{s}" for n in q_keys for s in _Q_SUFFIXES}
        | {f"fp32.{n}.{s}" for n in fp32_keys for s in _FP32_SUFFIXES}
        | {f"emb_rowv.{n}.{s}" for n in emb_keys for s in _EMB_ROWV_SUFFIXES}
    )


def _validate_key_lists(
    meta: dict[str, Any], sv: int
) -> tuple[list[str], list[str], list[str], set[str]]:
    q_keys, fp32_keys = meta.get("q_keys"), meta.get("fp32_keys")
    emb_keys = meta.get("emb_rowv_keys", []) if sv == SCHEMA_VERSION_V2 else []
    if (
        not isinstance(q_keys, list)
        or not isinstance(fp32_keys, list)
        or not isinstance(emb_keys, list)
    ):
        raise ValueError("meta key lists must be lists")
    if any(not isinstance(k, str) or not k for k in (*q_keys, *fp32_keys, *emb_keys)):
        raise ValueError("All key list entries must be non-empty strings")
    sets = (set(q_keys), set(fp32_keys), set(emb_keys))
    if any(len(s) != len(k) for s, k in zip(sets, (q_keys, fp32_keys, emb_keys), strict=True)):
        raise ValueError("Duplicate keys inside checkpoint key lists")
    if (sets[0] & sets[1]) or (sets[0] & sets[2]) or (sets[1] & sets[2]):
        raise ValueError("Overlapping keys between q_keys, fp32_keys, and emb_rowv_keys")
    return q_keys, fp32_keys, emb_keys, _expected_tensor_keys(q_keys, fp32_keys, emb_keys)


def _validate_tensor_meta(
    tkey: str, arr: Any, shapes: dict[str, Any], dtypes: dict[str, Any], mx: Any
) -> None:
    if not _is_array_like(arr, mx):
        raise ValueError(f"Checkpoint tensor {tkey!r} is not an MLX array: {type(arr).__name__}")
    if shapes.get(tkey) != [int(d) for d in arr.shape]:
        raise ValueError(f"Shape mismatch for {tkey!r}: {arr.shape} != {shapes.get(tkey)}")
    if dtypes.get(tkey) != str(arr.dtype):
        np_ok = isinstance(arr, np.ndarray) and dtypes.get(tkey) in (
            str(arr.dtype),
            f"mlx.core.{arr.dtype.name}",
            "bfloat16" if arr.dtype == np.dtype("<u2") else "",
        )
        if not np_ok:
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


def _build_emb_rowv_state(
    emb_keys: list[str], tensors: dict[str, Any], mx: Any
) -> tuple[dict[str, tuple[Any, Any, Any]], int]:
    out: dict[str, tuple[Any, Any, Any]] = {}
    total_params = 0
    for name in emb_keys:
        vr, mq, ms = (tensors[f"emb_rowv.{name}.{s}"] for s in _EMB_ROWV_SUFFIXES)
        if vr.dtype != mx.float32 or mq.dtype != mx.int8 or ms.dtype != mx.float32:
            raise ValueError(f"Invalid dtypes for emb_rowv state {name!r}")
        if len(mq.shape) != 2 or mq.shape[0] <= 0 or mq.shape[1] <= 0:
            raise ValueError(f"Invalid emb_rowv m_q_i8 shape for {name!r}: {mq.shape}")
        rows, cols = int(mq.shape[0]), int(mq.shape[1])
        n_blk = (cols + EMB_ROWV_BLOCK_C - 1) // EMB_ROWV_BLOCK_C
        if tuple(vr.shape) != (rows,) or tuple(ms.shape) != (rows, n_blk):
            raise ValueError(
                f"Mismatched emb_rowv shapes for {name!r}: vr={vr.shape} ms={ms.shape}"
            )
        out[name] = (vr, mq, ms)
        total_params += rows * cols
    return out, total_params


def _validate_all_tensors(
    expected: set[str], tensors: dict[str, Any], meta: dict[str, Any], mx: Any
) -> None:
    shapes, dtypes = meta.get("shapes"), meta.get("dtypes")
    if not isinstance(shapes, dict) or not isinstance(dtypes, dict):
        raise ValueError("meta['shapes'] and meta['dtypes'] must be dicts")
    for tkey in sorted(expected):
        _validate_tensor_meta(tkey, tensors[tkey], shapes, dtypes, mx)


def _commit_restored_state(
    opt: Any,
    header: tuple[int, int, float, str | None],
    q_res: tuple[dict[str, tuple[Any, Any, Any, Any]], int],
    f_res: tuple[dict[str, tuple[Any, Any, Any]], int],
    e_res: tuple[dict[str, tuple[Any, Any, Any]], int],
) -> None:
    opt.step_num, opt._last_lr, opt.base_weights_sha256 = header[1], header[2], header[3]
    opt.q_state, opt.zipsr_params, opt.zipsr_tensors = q_res[0], q_res[1], len(q_res[0])
    opt.fp32_state, opt.fp32_params, opt.fp32_tensors = f_res[0], f_res[1], len(f_res[0])
    opt.emb_rowv_state, opt.emb_rowv_params, opt.emb_rowv_tensors = (
        e_res[0],
        e_res[1],
        len(e_res[0]),
    )


def import_state_dict(
    opt: Any, state: dict[str, Any], mx: Any, *, strict_config: bool = True
) -> None:
    """Validate Schema v1/v2 checkpoint fail-closed and atomically replace optimizer state."""
    if not isinstance(state, dict) or set(state.keys()) != {"meta", "tensors"}:
        raise ValueError("Checkpoint state must be a dict with exact keys {'meta', 'tensors'}")
    meta, tensors = state["meta"], state["tensors"]
    if not isinstance(tensors, dict):
        raise ValueError("state['tensors'] must be a dict")
    header = _validate_meta_header(meta, opt.config, strict_config=strict_config)
    q_keys, fp32_keys, emb_keys, expected = _validate_key_lists(meta, header[0])
    if emb_keys and not hasattr(opt, "emb_rowv_state"):
        raise ValueError(
            "Schema v2 checkpoint contains emb_rowv keys unsupported by ZipSRAdamW; "
            "restore into ZipSRAdamWMLX(emb_state_mode='row_v_int8_m') instead."
        )
    if set(tensors.keys()) != expected:
        raise ValueError("Checkpoint tensor keys do not match meta key lists")
    _validate_all_tensors(expected, tensors, meta, mx)
    mx_tensors = {k: _to_mx_array(v, mx) for k, v in tensors.items()}
    _commit_restored_state(
        opt,
        header,
        _build_q_state(q_keys, mx_tensors, mx),
        _build_fp32_state(fp32_keys, mx_tensors, mx),
        _build_emb_rowv_state(emb_keys, mx_tensors, mx),
    )
