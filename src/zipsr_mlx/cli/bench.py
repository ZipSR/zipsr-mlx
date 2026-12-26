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
"""CLI benchmark runner (`zipsr-mlx-bench`) for CPU selftests and Apple Silicon sweeps."""

from __future__ import annotations

import argparse
import gc
import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from .. import __version__
from ..core.oracle import check_metal_source, step_adamw_cpu_ref
from ..core.policy import ZipSRConfig

_METAL_FILE = Path(__file__).resolve().parents[1] / "kernels" / "zipsr_metal.metal"
# Standard transformer block (q/k/v/o + SwiGLU gate/up/down); all dims divisible by 128.
_SCALE_PRESETS: dict[str, tuple[int, int, int]] = {
    "124m": (15, 768, 2560),  # 123.9M params
    "500m": (30, 1024, 4096),  # 503.3M params
    "1.5b": (28, 1536, 8960),  # 1420.3M params
    "7b": (28, 3584, 18944),  # 7141.9M params
    "14b": (44, 5120, 13824),  # 13956.5M params
    "32b": (60, 5120, 27648),  # 31771.9M params
}


def _machine_info() -> dict[str, Any]:
    mlx_ver: str | None = None
    try:
        import mlx.core as mx

        mlx_ver = getattr(mx, "__version__", None)
    except ImportError:
        mlx_ver = None
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "zipsr_mlx_version": __version__,
        "mlx_version": mlx_ver,
        "chip": _sysctl_str("machdep.cpu.brand_string"),
        "ram_gb": _sysctl_ram_gb(),
    }


def _sysctl_str(key: str) -> str:
    try:
        out = subprocess.check_output(["sysctl", "-n", key], text=True, stderr=subprocess.DEVNULL)
        return out.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _sysctl_ram_gb() -> float | None:
    raw = _sysctl_str("hw.memsize")
    if raw.isdigit():
        return round(int(raw) / (1024.0**3), 1)
    return None


def _run_cpu_selftest() -> dict[str, Any]:
    metal_chk = check_metal_source(_METAL_FILE)
    rng = np.random.default_rng(20261226)
    p0 = (rng.standard_normal(256).astype(np.float32) * np.float32(0.05)).view(np.uint32)
    g0 = rng.standard_normal(256).astype(np.float32) * np.float32(0.1)
    p1, mq, ms, vq, vs = step_adamw_cpu_ref(
        (p0 >> np.uint32(16)).astype(np.uint16),
        g0,
        np.zeros(128, dtype=np.uint8),
        np.ones(2, dtype=np.float32),
        np.zeros(128, dtype=np.uint8),
        np.ones(2, dtype=np.float32),
        cfg=ZipSRConfig(learning_rate=1e-3, weight_decay=0.0, seed=20261226),
    )
    return {
        "ok": True,
        "metal_static_check": metal_chk,
        "step1_ms_mean": float(np.mean(ms)),
        "step1_vs_mean": float(np.mean(vs)),
        "packed_bytes": int(p1.nbytes + mq.nbytes + ms.nbytes + vq.nbytes + vs.nbytes),
    }


def _clear_mlx_cache(mx: Any) -> None:
    fn = getattr(mx, "clear_cache", None) or getattr(
        getattr(mx, "metal", None), "clear_cache", None
    )
    if callable(fn):
        fn()


def _mlx_mem_gb(mx: Any, kind: str) -> float:
    fn = getattr(mx, f"get_{kind}_memory", None)
    if callable(fn):
        return float(fn()) / (1024.0**3)
    metal_fn = getattr(getattr(mx, "metal", None), f"get_{kind}_memory", None)
    return float(metal_fn()) / (1024.0**3) if callable(metal_fn) else 0.0


def _set_mlx_cache_limit(mx: Any, cache_limit_mb: int | None) -> int | None:
    if cache_limit_mb is None:
        return None
    if cache_limit_mb < 0:
        raise SystemExit(f"Invalid --cache-limit-mb: {cache_limit_mb} (must be >= 0)")
    limit_bytes = int(cache_limit_mb) * 1024 * 1024
    fn = getattr(mx, "set_cache_limit", None) or getattr(
        getattr(mx, "metal", None), "set_cache_limit", None
    )
    if callable(fn):
        fn(limit_bytes)
    return limit_bytes


def _reset_mlx_peak(mx: Any) -> None:
    fn = getattr(mx, "reset_peak_memory", None)
    fn() if callable(fn) else mx.metal.reset_peak_memory()


def _timed_step_ms(opt: Any, model: Any, grads: Any) -> float:
    t0 = time.perf_counter()
    opt.step_model(model, grads)
    return (time.perf_counter() - t0) * 1000.0


def _preset_shapes(scale: str) -> list[tuple[str, tuple[int, int]]]:
    nl, h, ffn = _SCALE_PRESETS[scale]
    block_shapes = (
        ("q", (h, h)),
        ("k", (h, h)),
        ("v", (h, h)),
        ("o", (h, h)),
        ("gate", (h, ffn)),
        ("up", (h, ffn)),
        ("down", (ffn, h)),
    )
    return [(f"l{i}_{tag}", sh) for i in range(nl) for tag, sh in block_shapes]


def _estimate_scale_gb(scale: str) -> float:
    total_params = sum(r * c for _, (r, c) in _preset_shapes(scale))
    # 3.0625 B/p persistent + 2.0 B/p BF16 gradient buffer
    return total_params * 5.0625 / (1024.0**3)


def _build_synth_pair(scale: str, mx: Any, nn: Any) -> tuple[Any, dict[str, Any]]:
    params = {k: mx.random.normal(sh).astype(mx.bfloat16) * 0.02 for k, sh in _preset_shapes(scale)}
    model = nn.Module()
    for k, v in params.items():
        setattr(model, k, v)
    grads = {k: mx.random.normal(v.shape).astype(mx.bfloat16) * 0.01 for k, v in params.items()}
    mx.eval(model.parameters(), grads)
    return model, grads


def _ram_warning(scale: str, ram_gb: float | None) -> str | None:
    est_gb = _estimate_scale_gb(scale)
    if ram_gb is not None and est_gb > ram_gb * 0.9:
        return f"Estimated {est_gb:.1f} GB exceeds RAM ({ram_gb:.1f} GB); swap thrashing likely."
    return None


def _bench_synthetic_scale(
    scale: str, ram_gb: float | None, *, cache_limit_mb: int | None = None
) -> dict[str, Any]:
    import mlx.core as mx
    import mlx.nn as nn

    from ..optim.adamw import ZipSRAdamW

    _set_mlx_cache_limit(mx, cache_limit_mb)
    _clear_mlx_cache(mx)
    model, grads = _build_synth_pair(scale, mx, nn)
    opt = ZipSRAdamW(learning_rate=1e-4)
    # Warm up Metal JIT compilation and state allocation before measuring steady-state peak.
    opt.step_model(model, grads)
    _reset_mlx_peak(mx)
    times_ms = [_timed_step_ms(opt, model, grads) for _ in range(5)]
    active, peak, cache = (
        _mlx_mem_gb(mx, "active"),
        _mlx_mem_gb(mx, "peak"),
        _mlx_mem_gb(mx, "cache"),
    )
    row: dict[str, Any] = {
        "scale": scale,
        "params_m": round(opt.zipsr_params / 1e6, 1),
        "active_gib": round(active, 3),
        "peak_gib": round(peak, 3),
        "cache_gib": round(cache, 3),
        "active_gb": round(active, 3),
        "peak_gb": round(peak, 3),
        "peak_over_active": round(peak / max(active, 1e-6), 3),
        "median_step_ms": round(float(np.median(times_ms)), 2),
    }
    del model, grads, opt
    gc.collect()
    _clear_mlx_cache(mx)
    if (warning := _ram_warning(scale, ram_gb)) is not None:
        row["warning"] = warning
    return row


def _parse_scales(raw: str) -> list[str]:
    items = [s.strip().lower() for s in raw.split(",") if s.strip()]
    bad = [s for s in items if s not in _SCALE_PRESETS]
    if bad:
        valid = ", ".join(_SCALE_PRESETS)
        raise SystemExit(f"Invalid scale(s): {bad}. Valid presets: {valid}")
    return items


def _emit_leaderboard_row(row: dict[str, Any], info: dict[str, Any]) -> str:
    chip = info.get("chip", "unknown")
    ram = info.get("ram_gb", "?")
    return (
        f"| `{chip}` ({ram} GB) | `{row['scale']}` | {row['params_m']}M | "
        f"{row['active_gb']} GB | {row['peak_gb']} GB | {row['peak_over_active']}x | "
        f"{row['median_step_ms']} ms |"
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `zipsr-mlx-bench`."""
    ap = argparse.ArgumentParser(description="Benchmark ZipSR-MLX on Apple Silicon or CPU.")
    ap.add_argument("--cpu-selftest", action="store_true")
    ap.add_argument("--scales", default="")
    ap.add_argument("--cache-limit-mb", type=int, default=None)
    ap.add_argument("--emit-leaderboard-row", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    if args.cache_limit_mb is not None and args.cache_limit_mb < 0:
        raise SystemExit(f"Invalid --cache-limit-mb: {args.cache_limit_mb} (must be >= 0)")

    payload: dict[str, Any] = {"machine": _machine_info()}
    if args.cache_limit_mb is not None:
        payload["cache_limit_mb"] = int(args.cache_limit_mb)
    if args.cpu_selftest or not args.scales:
        payload["cpu_selftest"] = _run_cpu_selftest()
    if args.scales:
        scales = _parse_scales(args.scales)
        rows = [
            _bench_synthetic_scale(
                s, payload["machine"]["ram_gb"], cache_limit_mb=args.cache_limit_mb
            )
            for s in scales
        ]
        payload["scales"] = rows
        if args.emit_leaderboard_row:
            payload["leaderboard_markdown"] = [
                _emit_leaderboard_row(r, payload["machine"]) for r in rows
            ]
    text = json.dumps(payload, indent=2) + "\n"
    if args.out is not None:
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
