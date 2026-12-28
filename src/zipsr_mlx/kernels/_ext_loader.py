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
"""Safe dual-path loader and MLX minor-version ABI guard for zipsr_mlx_ext (Layer 1)."""

from __future__ import annotations

import importlib
import warnings
from typing import Any

_WARNED_ABI_KEYS: set[tuple[str, str]] = set()


def _minor_tuple(ver: str) -> tuple[int, int] | None:
    parts = str(ver).strip().split(".")
    if len(parts) < 2:
        return None
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return None


def _warn_once(key: tuple[str, str], msg: str) -> None:
    if key not in _WARNED_ABI_KEYS:
        _WARNED_ABI_KEYS.add(key)
        warnings.warn(msg, RuntimeWarning, stacklevel=3)


def _check_mlx_abi(mod: Any, *, strict: bool) -> bool:
    compiled_fn = getattr(mod, "compiled_mlx_version", None)
    if not callable(compiled_fn):
        return True
    compiled_ver = str(compiled_fn())
    if compiled_ver in ("", "unknown"):
        return True
    try:
        import mlx.core as mx

        runtime_ver = str(getattr(mx, "__version__", ""))
    except ImportError:
        return True
    if runtime_ver == compiled_ver:
        return True
    msg = (
        f"zipsr_mlx_ext compiled against mlx=={compiled_ver} but runtime mlx=={runtime_ver} "
        "(ABI mismatch); rebuild with `zipsr-mlx-build-ext`."
    )
    if strict:
        raise RuntimeError(msg)
    _warn_once((compiled_ver, runtime_ver), msg)
    return False


def _is_abi_mismatch_error(exc: BaseException) -> bool:
    text = f"{exc} {exc.__cause__ or ''}"
    return "ABI mismatch" in text or "compiled against mlx==" in text


def _handle_import_error(exc: BaseException, *, strict: bool) -> bool:
    if not _is_abi_mismatch_error(exc):
        return False
    msg = str(exc.__cause__) if exc.__cause__ is not None else str(exc)
    if strict:
        raise RuntimeError(msg) from exc
    _warn_once(("pyinit", msg), msg)
    return True


def try_load_cpp_extension(
    *,
    strict: bool = False,
    required_symbols: tuple[str, ...] = ("zipsr_inplace_step",),
) -> Any | None:
    """Load packaged or top-level zipsr_mlx_ext with exact MLX version ABI guard."""
    mod: Any | None = None
    last_err: BaseException | None = None
    for mod_name in ("zipsr_mlx.kernels.zipsr_mlx_ext", "zipsr_mlx_ext"):
        try:
            mod = importlib.import_module(mod_name)
            break
        except (ImportError, OSError) as exc:
            last_err = exc
            if _handle_import_error(exc, strict=strict):
                return None
    if mod is None:
        if strict:
            raise RuntimeError(
                f"zipsr_mlx_ext unavailable (build via `zipsr-mlx-build-ext`): {last_err}"
            ) from last_err
        return None
    missing = [s for s in required_symbols if not callable(getattr(mod, s, None))]
    if missing:
        if strict:
            raise RuntimeError(f"zipsr_mlx_ext missing required symbol(s): {missing}")
        return None
    if not _check_mlx_abi(mod, strict=strict):
        return None
    return mod


def probe_ext_capabilities() -> dict[str, Any]:
    """Return non-throwing capability summary for CLI diagnostics."""
    mod = try_load_cpp_extension(strict=False)
    if mod is None:
        return {"available": False, "compiled_mlx_version": None, "metal_compile_path": None}
    info_fn = getattr(mod, "backend_info", None)
    if callable(info_fn):
        return {"available": True, **dict(info_fn())}
    return {"available": True, "compiled_mlx_version": "unknown", "metal_compile_path": "unknown"}
