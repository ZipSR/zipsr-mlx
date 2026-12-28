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
"""Metal 3.1 source bundling, body extraction, and cached compilation for metal_py fallback."""

from __future__ import annotations

import importlib.resources
import inspect
import re
import warnings
from typing import Any

_KERNEL_CACHE: dict[str, Any] = {}
_WARNED_NO_COMPILE_OPTIONS: bool = False
METAL_UNIT_ORDER: tuple[str, ...] = (
    "zipsr_metal.metal",
    "zipsr_metal_emb.metal",
    "zipsr_metal_ext.metal",
    "zipsr_metal_muon_wb.metal",
)


def _import_mlx() -> Any:
    import mlx.core as mx

    return mx


def _read_metal_source() -> str:
    pkg = importlib.resources.files("zipsr_mlx.kernels")
    parts: list[str] = []
    for unit in METAL_UNIT_ORDER:
        res = pkg.joinpath(unit)
        if res.is_file():
            parts.append(res.read_text(encoding="utf-8"))
    if not parts:
        raise ValueError("No Metal shader files found in zipsr_mlx.kernels")
    return "\n".join(parts)


def _strip_line_comments(src: str) -> str:
    return "\n".join(re.sub(r"//.*$", "", ln) for ln in src.splitlines())


def _extract_body(src: str, fn_name: str) -> str:
    clean = _strip_line_comments(src)
    match = re.search(rf"kernel\s+void\s+{re.escape(fn_name)}\s*\(", clean)
    if match is None:
        raise ValueError(f"Kernel {fn_name!r} not found in zipsr_metal*.metal")
    start = clean.find(") {", match.start())
    if start < 0:
        raise ValueError(f"Malformed kernel signature for {fn_name!r}")
    i = start + 3
    depth = 1
    while i < len(clean) and depth > 0:
        ch = clean[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
        i += 1
    if depth != 0:
        raise ValueError(f"Unbalanced braces in kernel {fn_name!r}")
    body = clean[start + 3 : i - 1].strip()
    if not body:
        raise ValueError(f"Extracted empty body for kernel {fn_name!r}")
    return body + "\n"


def _load_metal_parts() -> tuple[str, str]:
    raw = _read_metal_source()
    marker = "kernel void "
    idx = raw.find(marker)
    if idx < 0:
        raise ValueError("No kernel definition found in zipsr_metal*.metal")
    return raw[:idx], raw


def _supports_compile_options(mx: Any) -> bool:
    fn = mx.fast.metal_kernel
    try:
        if "compile_options" in inspect.signature(fn).parameters:
            return True
    except (TypeError, ValueError):
        pass
    return "compile_options" in (getattr(fn, "__doc__", None) or "")


def _warn_no_compile_options() -> None:
    global _WARNED_NO_COMPILE_OPTIONS
    if not _WARNED_NO_COMPILE_OPTIONS:
        _WARNED_NO_COMPILE_OPTIONS = True
        warnings.warn(
            "mx.fast.metal_kernel lacks compile_options math_mode='safe'; "
            "falling back to #pragma STDC FP_CONTRACT OFF guard only.",
            RuntimeWarning,
            stacklevel=3,
        )


def _compile_cached(
    cache_key: str,
    input_names: list[str],
    output_names: list[str],
    source: str,
) -> Any:
    if cache_key in _KERNEL_CACHE:
        return _KERNEL_CACHE[cache_key]
    mx = _import_mlx()
    header, _ = _load_metal_parts()
    kwargs: dict[str, Any] = {
        "name": cache_key,
        "input_names": input_names,
        "output_names": output_names,
        "header": header,
        "source": source,
        "ensure_row_contiguous": True,
    }
    if _supports_compile_options(mx):
        try:
            compiled = mx.fast.metal_kernel(**kwargs, compile_options={"math_mode": "safe"})
        except (TypeError, ValueError):
            _warn_no_compile_options()
            compiled = mx.fast.metal_kernel(**kwargs)
    else:
        _warn_no_compile_options()
        compiled = mx.fast.metal_kernel(**kwargs)
    _KERNEL_CACHE[cache_key] = compiled
    return compiled
