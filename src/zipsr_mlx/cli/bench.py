# Copyright 2026 A2O Labs (Apache-2.0).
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

from ..core.oracle import check_metal_source, step_adamw_cpu_ref
from ..core.policy import ZipSRConfig

_METAL_FILE = Path(__file__).resolve().parents[1] / "kernels" / "zipsr_metal.metal"
_SCALE_PRESETS: dict[str, tuple[int, int, int]] = {
    "124m": (12, 768, 3072),
    "500m": (24, 1024, 4096),
    "1.5b": (28, 1536, 8960),
    "7b": (28, 3584, 18944),
    "14b": (48, 5120, 13824),
    "32b": (64, 5120, 27648),
}


def _machine_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "chip": _sysctl_str("machdep.cpu.brand_string"),
        "ram_gb": _sysctl_ram_gb(),
    }
    return info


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
    fn = getattr(mx, "clear_cache", None) or getattr(mx.metal, "clear_cache", None)
    if callable(fn):
        fn()


def _mlx_mem_gb(mx: Any, kind: str) -> float:
    fn = getattr(mx, f"get_{kind}_memory", None)
    val = fn() if callable(fn) else getattr(mx.metal, f"get_{kind}_memory")()
    return float(val) / (1024.0**3)


def _reset_mlx_peak(mx: Any) -> None:
    fn = getattr(mx, "reset_peak_memory", None)
    fn() if callable(fn) else mx.metal.reset_peak_memory()


def _timed_step_ms(opt: Any, model: Any, grads: Any) -> float:
    t0 = time.perf_counter()
    opt.step_model(model, grads)
    return (time.perf_counter() - t0) * 1000.0


def _preset_shapes(scale: str) -> list[tuple[str, tuple[int, int]]]:
    nl, h, ffn = _SCALE_PRESETS[scale]
    return [
        (f"l{i}_p{j}", sh)
        for i in range(nl)
        for j, sh in enumerate(((h, ffn), (ffn, h), (h, h), (h, h)))
    ]


def _build_synth_pair(scale: str, mx: Any, nn: Any) -> tuple[Any, dict[str, Any]]:
    params = {k: mx.random.normal(sh).astype(mx.bfloat16) * 0.02 for k, sh in _preset_shapes(scale)}
    model = nn.Module()
    for k, v in params.items():
        setattr(model, k, v)
    grads = {k: mx.random.normal(v.shape).astype(mx.bfloat16) * 0.01 for k, v in params.items()}
    mx.eval(model.parameters(), grads)
    return model, grads


def _bench_synthetic_scale(scale: str) -> dict[str, Any]:
    import mlx.core as mx
    import mlx.nn as nn

    from ..optim.adamw import ZipSRAdamW

    _clear_mlx_cache(mx)
    model, grads = _build_synth_pair(scale, mx, nn)
    opt = ZipSRAdamW(learning_rate=1e-4)
    _reset_mlx_peak(mx)
    times_ms = [_timed_step_ms(opt, model, grads) for _ in range(3)]
    active, peak = _mlx_mem_gb(mx, "active"), _mlx_mem_gb(mx, "peak")
    params_m = round(opt.zipsr_params / 1e6, 1)
    del model, grads, opt
    gc.collect()
    _clear_mlx_cache(mx)
    return {
        "scale": scale,
        "params_m": params_m,
        "active_gb": round(active, 3),
        "peak_gb": round(peak, 3),
        "peak_over_active": round(peak / max(active, 1e-6), 3),
        "median_step_ms": round(float(np.median(times_ms)), 2),
    }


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
    ap.add_argument("--emit-leaderboard-row", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    payload: dict[str, Any] = {"machine": _machine_info()}
    if args.cpu_selftest or not args.scales:
        payload["cpu_selftest"] = _run_cpu_selftest()
    if args.scales:
        rows = [
            _bench_synthetic_scale(s.strip().lower()) for s in args.scales.split(",") if s.strip()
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
