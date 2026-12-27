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
"""Clean-room 256B-tensor / 16KiB-shard aligned safetensors mmap I/O (D-8 / AUG-2 P2-2)."""

from __future__ import annotations

import hashlib
import json
import mmap
import os
import struct
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

TENSOR_ALIGN_BYTES = 256
PAGE_ALIGN_BYTES = 16384
_PAD_PREFIX = "__zipsr_"

_NP_TO_ST_DTYPE: dict[str, str] = {
    "bool": "BOOL",
    "uint8": "U8",
    "int8": "I8",
    "uint16": "U16",
    "int16": "I16",
    "uint32": "U32",
    "int32": "I32",
    "uint64": "U64",
    "int64": "I64",
    "float16": "F16",
    "float32": "F32",
    "float64": "F64",
}
_ST_TO_NP_DTYPE: dict[str, np.dtype[Any]] = {
    "BOOL": np.dtype("bool"),
    "U8": np.dtype("uint8"),
    "I8": np.dtype("int8"),
    "U16": np.dtype("<u2"),
    "I16": np.dtype("<i2"),
    "BF16": np.dtype("<u2"),
    "U32": np.dtype("<u4"),
    "I32": np.dtype("<i4"),
    "U64": np.dtype("<u8"),
    "I64": np.dtype("<i8"),
    "F16": np.dtype("<f2"),
    "F32": np.dtype("<f4"),
    "F64": np.dtype("<f8"),
}


def validate_mmap_shard_alignment(
    file_size: int,
    *,
    page_align: int = PAGE_ALIGN_BYTES,
    mmap_offset: int = 0,
) -> None:
    """Fail-closed pre-check before mmap(offset=0) / Metal newBufferWithBytesNoCopy.

    Prevents SIGBUS on truncated shards (KS-AUG2-SIGBUS) and EINVAL from passing
    sub-page 256 B intra-file offsets directly to POSIX mmap (KS-AUG2-MMAP-EINVAL).
    """
    if isinstance(page_align, bool) or page_align <= 0 or (page_align & (page_align - 1)) != 0:
        raise ValueError(f"page_align must be a positive power of two, got {page_align!r}")
    if isinstance(file_size, bool) or file_size <= 0 or (file_size % page_align) != 0:
        raise ValueError(
            f"Unaligned mmap shard size {file_size}: must be positive and divisible by {page_align}"
        )
    if isinstance(mmap_offset, bool) or mmap_offset < 0 or (mmap_offset % page_align) != 0:
        raise ValueError(
            f"Invalid mmap offset {mmap_offset}: must be 0 or multiple of {page_align}"
        )


def _is_bf16_object(arr: Any) -> bool:
    dt = getattr(arr, "dtype", None)
    return dt is not None and str(dt).lower().endswith("bfloat16")


def _extract_bf16_u16(arr: Any) -> np.ndarray:
    if isinstance(arr, np.ndarray):
        if arr.dtype.itemsize != 2:
            raise ValueError(f"BF16 tensor requires 2-byte elements, got {arr.dtype!r}")
        return np.ascontiguousarray(arr).view(np.dtype("<u2"))
    view_fn = getattr(arr, "view", None)
    mx_mod = sys.modules.get("mlx.core")
    if mx_mod is not None and callable(view_fn):
        return np.ascontiguousarray(np.asarray(view_fn(mx_mod.uint16))).astype("<u2", copy=False)
    np_arr = np.ascontiguousarray(np.asarray(arr))
    if np_arr.dtype.itemsize != 2:
        raise ValueError(f"BF16 tensor requires 2-byte elements, got {np_arr.dtype!r}")
    return np_arr.view(np.dtype("<u2"))


def _canonical_array(
    arr: Any, dtype_override: str | None = None
) -> tuple[str, tuple[int, ...], bytes]:
    if dtype_override == "BF16" or _is_bf16_object(arr):
        u16 = _extract_bf16_u16(arr)
        return "BF16", tuple(int(d) for d in u16.shape), u16.tobytes()
    np_arr = np.ascontiguousarray(np.asarray(arr))
    dt_name = np_arr.dtype.name
    if dt_name not in _NP_TO_ST_DTYPE:
        raise ValueError(f"Unsupported safetensors dtype: {dt_name!r}")
    st_dt = _NP_TO_ST_DTYPE[dt_name]
    if dtype_override is not None and dtype_override != st_dt:
        raise ValueError(
            f"Tensor dtype override {dtype_override!r} mismatches array dtype {st_dt!r}"
        )
    le_arr = (
        np_arr
        if st_dt in ("BOOL", "U8", "I8")
        else np_arr.astype(f"<{np_arr.dtype.str[1:]}", copy=False)
    )
    return st_dt, tuple(int(d) for d in le_arr.shape), le_arr.tobytes()


def compute_weights_sha256(
    tensors: dict[str, Any],
    *,
    tensor_dtypes: dict[str, str] | None = None,
) -> str:
    """Compute layout-invariant SHA-256 over canonical sorted non-pad tensors only."""
    h = hashlib.sha256()
    dt_map = tensor_dtypes or {}
    for name in sorted(tensors.keys()):
        if name.startswith(_PAD_PREFIX) or name == "__metadata__":
            continue
        st_dt, shape, raw = _canonical_array(tensors[name], dtype_override=dt_map.get(name))
        header = f"{name}|{st_dt}|{','.join(str(d) for d in shape)}|{len(raw)}\n"
        h.update(header.encode("utf-8"))
        h.update(raw)
    return h.hexdigest()


def _pad_len(offset: int, align: int) -> int:
    if align <= 1:
        return 0
    rem = offset % align
    return 0 if rem == 0 else (align - rem)


def _encode_padded_header(header_obj: dict[str, Any], align_bytes: int) -> bytes:
    raw = json.dumps(header_obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
    pad = _pad_len(8 + len(raw), align_bytes)
    return raw + (b" " * pad)


def _append_tensor_entry(
    entries: dict[str, Any],
    chunks: list[tuple[str, bytes]],
    name: str,
    arr: Any,
    cursor: int,
    align_bytes: int,
    dtype_override: str | None = None,
) -> int:
    if name.startswith(_PAD_PREFIX) or name == "__metadata__":
        raise ValueError(f"Reserved tensor key not allowed in user payload: {name!r}")
    st_dt, shape, raw = _canonical_array(arr, dtype_override=dtype_override)
    gap = _pad_len(cursor, align_bytes)
    if gap > 0:
        pname = f"__zipsr_pad_{len(chunks)}"
        entries[pname] = {"dtype": "U8", "shape": [gap], "data_offsets": [cursor, cursor + gap]}
        chunks.append((pname, b"\x00" * gap))
        cursor += gap
    entries[name] = {
        "dtype": st_dt,
        "shape": list(shape),
        "data_offsets": [cursor, cursor + len(raw)],
    }
    chunks.append((name, raw))
    return cursor + len(raw)


def _plan_layout(
    tensors: dict[str, Any],
    meta: dict[str, str],
    align_bytes: int,
    shard_pad_bytes: int,
    tensor_dtypes: dict[str, str] | None = None,
) -> tuple[bytes, list[tuple[str, bytes]]]:
    entries: dict[str, Any] = {"__metadata__": dict(meta)}
    chunks: list[tuple[str, bytes]] = []
    dt_map = tensor_dtypes or {}
    cursor = 0
    for name in sorted(tensors.keys()):
        cursor = _append_tensor_entry(
            entries, chunks, name, tensors[name], cursor, align_bytes, dt_map.get(name)
        )
    if shard_pad_bytes <= 0:
        return _encode_padded_header(entries, align_bytes), chunks
    header_bytes, tail_bytes = _solve_shard_tail(entries, cursor, align_bytes, shard_pad_bytes)
    if tail_bytes > 0:
        entries["__zipsr_shard_pad"] = {
            "dtype": "U8",
            "shape": [tail_bytes],
            "data_offsets": [cursor, cursor + tail_bytes],
        }
        chunks.append(("__zipsr_shard_pad", b"\x00" * tail_bytes))
        header_bytes = _encode_padded_header(entries, align_bytes)
    return header_bytes, chunks


def _solve_shard_tail(
    entries: dict[str, Any], cursor: int, align_bytes: int, shard_pad_bytes: int
) -> tuple[bytes, int]:
    probe_header = _encode_padded_header(entries, align_bytes)
    if (8 + len(probe_header) + cursor) % shard_pad_bytes == 0:
        return probe_header, 0
    tail = 1
    for _ in range(4):
        cand = dict(entries)
        cand["__zipsr_shard_pad"] = {
            "dtype": "U8",
            "shape": [tail],
            "data_offsets": [cursor, cursor + tail],
        }
        hdr = _encode_padded_header(cand, align_bytes)
        rem = (8 + len(hdr) + cursor) % shard_pad_bytes
        new_tail = shard_pad_bytes - rem if rem != 0 else shard_pad_bytes
        if new_tail == tail:
            return hdr, tail
        tail = new_tail
    raise RuntimeError("Failed to converge 16 KiB shard tail padding length")


def _write_safetensors_file(
    out_path: Path, header_bytes: bytes, chunks: list[tuple[str, bytes]]
) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        for _, blob in chunks:
            fh.write(blob)
    return out_path.stat().st_size


def save_aligned_safetensors(
    path: str | Path,
    tensors: dict[str, Any],
    *,
    metadata: dict[str, str] | None = None,
    align_bytes: int = TENSOR_ALIGN_BYTES,
    shard_pad_bytes: int = PAGE_ALIGN_BYTES,
    tensor_dtypes: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Write safetensors with 256 B tensor offsets, 16384 B shard tail, and layout-invariant SHA-256."""
    if align_bytes < 0 or shard_pad_bytes < 0:
        raise ValueError("align_bytes and shard_pad_bytes must be >= 0")
    weights_sha = compute_weights_sha256(tensors, tensor_dtypes=tensor_dtypes)
    meta = {
        **{str(k): str(v) for k, v in (metadata or {}).items()},
        "weights_sha256": weights_sha,
        "zipsr_align_bytes": str(align_bytes),
        "zipsr_shard_pad_bytes": str(shard_pad_bytes),
    }
    header_bytes, chunks = _plan_layout(
        tensors, meta, align_bytes, shard_pad_bytes, tensor_dtypes=tensor_dtypes
    )
    out_path = Path(path)
    total_bytes = _write_safetensors_file(out_path, header_bytes, chunks)
    if shard_pad_bytes > 0:
        validate_mmap_shard_alignment(total_bytes, page_align=shard_pad_bytes)
    return {
        "path": str(out_path),
        "file_size": total_bytes,
        "data_start": 8 + len(header_bytes),
        "weights_sha256": weights_sha,
    }


class AlignedMmapCheckpoint:
    """Whole-file mmap(offset=0) safetensors view with explicit GPU fence before munmap."""

    def __init__(
        self,
        mm: mmap.mmap,
        fd: int,
        tensors: dict[str, np.ndarray],
        metadata: dict[str, str],
        tensor_offsets: dict[str, int],
        gpu_completion_fence: Callable[[], None] | None = None,
        tensor_dtypes: dict[str, str] | None = None,
    ) -> None:
        self._mm: mmap.mmap | None = mm
        self._fd: int | None = fd
        self.tensors = tensors
        self.metadata = metadata
        self.tensor_offsets = tensor_offsets
        self.tensor_dtypes = dict(tensor_dtypes or {})
        self._gpu_completion_fence = gpu_completion_fence
        self.closed = False

    def close(self) -> None:
        """Execute completion barrier, release views, and munmap cleanly."""
        if self.closed:
            return
        if self._gpu_completion_fence is not None:
            self._gpu_completion_fence()
        self.tensors.clear()
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
        self.closed = True

    def __enter__(self) -> AlignedMmapCheckpoint:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def _parse_safetensors_header(mm: mmap.mmap, file_size: int) -> tuple[int, dict[str, Any]]:
    if file_size < 8:
        raise ValueError(f"Truncated safetensors shard: {file_size} bytes")
    (hdr_len,) = struct.unpack("<Q", mm[:8])
    data_start = 8 + hdr_len
    if hdr_len == 0 or data_start > file_size:
        raise ValueError(f"Invalid safetensors header length {hdr_len} for size {file_size}")
    header = json.loads(mm[8:data_start].decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("Safetensors header must be a JSON object")
    return data_start, header


def _slice_one_tensor(
    mm: mmap.mmap, data_start: int, data_len: int, key: str, spec: dict[str, Any]
) -> tuple[np.ndarray, int]:
    start, end = int(spec["data_offsets"][0]), int(spec["data_offsets"][1])
    if start < 0 or end < start or end > data_len:
        raise ValueError(f"Out-of-bounds tensor offsets for {key!r}: {(start, end)}")
    np_dt = _ST_TO_NP_DTYPE[spec["dtype"]]
    abs_start = data_start + start
    view = np.frombuffer(mm, dtype=np_dt, count=(end - start) // np_dt.itemsize, offset=abs_start)
    return view.reshape(tuple(int(d) for d in spec["shape"])), abs_start


def _slice_mmap_tensors(
    mm: mmap.mmap, data_start: int, file_size: int, header: dict[str, Any]
) -> tuple[dict[str, np.ndarray], dict[str, int], dict[str, str]]:
    tensors: dict[str, np.ndarray] = {}
    offsets: dict[str, int] = {}
    dtypes: dict[str, str] = {}
    data_len = file_size - data_start
    for key, spec in header.items():
        if key == "__metadata__" or key.startswith(_PAD_PREFIX):
            continue
        tensors[key], offsets[key] = _slice_one_tensor(mm, data_start, data_len, key, spec)
        dtypes[key] = str(spec["dtype"])
    return tensors, offsets, dtypes


def load_aligned_safetensors_mmap(
    path: str | Path,
    *,
    verify_sha256: bool = True,
    page_align: int = PAGE_ALIGN_BYTES,
    gpu_completion_fence: Callable[[], None] | None = None,
) -> AlignedMmapCheckpoint:
    """Validate 16384 B shard size BEFORE whole-file mmap(offset=0) and strip __zipsr_*pad* keys."""
    file_size = Path(path).stat().st_size
    validate_mmap_shard_alignment(file_size, page_align=page_align, mmap_offset=0)

    fd = os.open(str(path), os.O_RDONLY)
    mm: mmap.mmap | None = None
    tensors: dict[str, np.ndarray] = {}
    try:
        mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ, offset=0)
        data_start, header = _parse_safetensors_header(mm, file_size)
        meta = dict(header.get("__metadata__", {}))
        tensors, offsets, dtypes = _slice_mmap_tensors(mm, data_start, file_size, header)
        if verify_sha256 and "weights_sha256" in meta:
            expected_sha = meta["weights_sha256"]
            if compute_weights_sha256(tensors, tensor_dtypes=dtypes) != expected_sha:
                raise ValueError(f"Checkpoint weights_sha256 mismatch: expected {expected_sha}")
        return AlignedMmapCheckpoint(
            mm=mm,
            fd=fd,
            tensors=tensors,
            metadata=meta,
            tensor_offsets=offsets,
            gpu_completion_fence=gpu_completion_fence,
            tensor_dtypes=dtypes,
        )
    except Exception:
        tensors.clear()
        if mm is not None:
            mm.close()
        os.close(fd)
        raise


def _np_to_mx_zero_copy(arr: np.ndarray, st_dtype: str, mx: Any) -> Any:
    view_arr = mx.array(arr)
    if st_dtype == "BF16":
        return view_arr.view(mx.bfloat16)
    return view_arr


def save_optimizer_safetensors(
    opt: Any,
    path: str | Path,
    *,
    base_weights_sha256: str | None = None,
    align_bytes: int = TENSOR_ALIGN_BYTES,
    shard_pad_bytes: int = PAGE_ALIGN_BYTES,
) -> dict[str, Any]:
    """Save ZipSRAdamW / ZipSRAdamWMLX (Schema v1/v2) or ZipSRMuon state to aligned safetensors."""
    try:
        state = opt.state_dict(base_weights_sha256=base_weights_sha256)
    except TypeError:
        state = opt.state_dict()
    meta_json = json.dumps(state["meta"], sort_keys=True, separators=(",", ":"))
    meta_kv: dict[str, str] = {"zipsr_meta_json": meta_json}
    tensors: dict[str, Any] = dict(state["tensors"])
    if "aux" in state:
        aux_state = state["aux"]
        meta_kv["zipsr_aux_meta_json"] = json.dumps(
            aux_state["meta"], sort_keys=True, separators=(",", ":")
        )
        for k, v in aux_state["tensors"].items():
            tensors[f"aux::{k}"] = v
    return save_aligned_safetensors(
        path,
        tensors,
        metadata=meta_kv,
        align_bytes=align_bytes,
        shard_pad_bytes=shard_pad_bytes,
    )


def _unpack_safetensors_payload(
    ckpt: AlignedMmapCheckpoint, mx: Any
) -> dict[str, Any]:
    main_t: dict[str, Any] = {}
    aux_t: dict[str, Any] = {}
    for k, np_arr in ckpt.tensors.items():
        mx_arr = _np_to_mx_zero_copy(np_arr, ckpt.tensor_dtypes.get(k, ""), mx)
        if k.startswith("aux::"):
            aux_t[k[5:]] = mx_arr
        else:
            main_t[k] = mx_arr
    all_mx = [*main_t.values(), *aux_t.values()]
    if all_mx and callable(getattr(mx, "eval", None)):
        mx.eval(*all_mx)
    meta = json.loads(ckpt.metadata["zipsr_meta_json"])
    if "zipsr_aux_meta_json" in ckpt.metadata:
        return {
            "meta": meta,
            "tensors": main_t,
            "aux": {"meta": json.loads(ckpt.metadata["zipsr_aux_meta_json"]), "tensors": aux_t},
        }
    return {"meta": meta, "tensors": main_t}


def load_optimizer_safetensors(
    opt: Any,
    path: str | Path,
    *,
    strict_config: bool = True,
    verify_sha256: bool = True,
) -> dict[str, str]:
    """Load aligned safetensors checkpoint zero-copy into ZipSRAdamW, ZipSRAdamWMLX, or ZipSRMuon."""
    from ._shared import import_mx

    mx = import_mx()
    with load_aligned_safetensors_mmap(path, verify_sha256=verify_sha256) as ckpt:
        if "zipsr_meta_json" not in ckpt.metadata:
            raise ValueError("Missing 'zipsr_meta_json' metadata in optimizer safetensors")
        opt.load_state_dict(_unpack_safetensors_payload(ckpt, mx), strict_config=strict_config)
        return dict(ckpt.metadata)
