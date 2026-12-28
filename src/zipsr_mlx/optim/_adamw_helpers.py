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
"""Grad-path cleanup, chunking, and cached-state validators for ZipSRAdamW."""

from __future__ import annotations

import dataclasses
from typing import Any

from ..core.policy import StepScalars, is_cautious_exempt_param, is_no_decay_param
from ._shared import sum_tied_grads


def _clear_grad_dict(node: dict[Any, Any], path: str) -> bool:
    if path in node:
        del node[path]
        return True
    dot = path.find(".")
    while dot >= 0:
        head = path[:dot]
        if head in node and _clear_grad_path(node[head], path[dot + 1 :]):
            return True
        dot = path.find(".", dot + 1)
    return False


def _clear_grad_path(node: Any, path: str) -> bool:
    if isinstance(node, dict):
        return _clear_grad_dict(node, path)
    if not isinstance(node, list):
        return False
    head, sep, tail = path.partition(".")
    if not head.isdigit():
        return False
    idx = int(head)
    if idx < 0 or idx >= len(node):
        return False
    if not sep:
        node[idx] = None
        return True
    return _clear_grad_path(node[idx], tail)


def _clear_group_grads(paths: list[str], grads: Any) -> None:
    for path in paths:
        _clear_grad_path(grads, path)


def _group_no_decay(paths: list[str], shape: tuple[int, ...]) -> bool:
    return any(is_no_decay_param(p_path, shape) for p_path in paths)


def _group_cautious_exempt(paths: list[str]) -> bool:
    return any(is_cautious_exempt_param(p_path) for p_path in paths)


def _append_updates(updates: list[tuple[str, Any]], paths: list[str], val: Any) -> None:
    for path in paths:
        updates.append((path, val))


def _pop_chunk_with_grads(
    groups: list[tuple[list[str], Any]],
    limit: int,
    flat_g: dict[str, Any],
    mx: Any,
) -> list[tuple[list[str], Any, Any]]:
    batch: list[tuple[list[str], Any, Any]] = []
    while groups and len(batch) < limit:
        paths, param = groups.pop(0)
        grad = sum_tied_grads(paths, flat_g, mx)
        if grad is not None:
            batch.append((paths, param, grad))
        else:
            del param
    return batch


def _validate_cached_q_state(name: str, entry: tuple[Any, ...], numel: int, mx: Any) -> None:
    if len(entry) != 4:
        raise ValueError(f"Cached q_state[{name!r}] must be a 4-tuple, got length {len(entry)}")
    specs = (
        ("mq", entry[0], numel // 2, mx.uint8),
        ("ms", entry[1], numel // 128, mx.float32),
        ("vq", entry[2], numel // 2, mx.uint8),
        ("vs", entry[3], numel // 128, mx.float32),
    )
    for label, arr, exp_size, exp_dt in specs:
        if int(getattr(arr, "size", -1)) != exp_size or getattr(arr, "dtype", None) != exp_dt:
            raise ValueError(
                f"Cached q_state[{name!r}].{label} mismatch for numel={numel}: "
                f"expected size={exp_size} dtype={exp_dt}, "
                f"got size={getattr(arr, 'size', None)} dtype={getattr(arr, 'dtype', None)}"
            )


def _validate_cached_fp32_state(
    name: str, entry: tuple[Any, ...], shape: tuple[int, ...], mx: Any
) -> None:
    if len(entry) != 3:
        raise ValueError(f"Cached fp32_state[{name!r}] must be a 3-tuple, got length {len(entry)}")
    for label, arr in zip(("w32", "m32", "v32"), entry, strict=True):
        if tuple(getattr(arr, "shape", ())) != shape or getattr(arr, "dtype", None) != mx.float32:
            raise ValueError(
                f"Cached fp32_state[{name!r}].{label} mismatch: expected shape={shape} "
                f"dtype={mx.float32}, got shape={getattr(arr, 'shape', None)} "
                f"dtype={getattr(arr, 'dtype', None)}"
            )


@dataclasses.dataclass
class _StepContext:
    step_bc: int
    sc: StepScalars
    sc_nodecay: StepScalars
    fparams_decay: Any
    fparams_nodecay: Any
    step_u_pair: tuple[Any, Any]
    fp32_scalars: tuple[tuple[Any, ...], tuple[Any, ...]]
    fp16_paths: list[str]
    mx: Any
    tree_unflatten: Any
