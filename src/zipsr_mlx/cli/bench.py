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
import math
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .. import __version__
from ..core.oracle import check_metal_source, step_adamw_cpu_ref
from ..core.policy import ZipSRConfig
from ..kernels._ext_loader import probe_ext_capabilities, try_load_cpp_extension
from ._fair_6axis import (
    HARDWARE_SCOPE,
    classify_model_tier,
    collect_silicon_metadata,
    evaluate_fair_validity,
    process_rss_gib,
    read_macos_swap_used_mb,
)
from ._plan_cli import add_plan_args, run_plan_cli

_METAL_FILE = Path(__file__).resolve().parents[1] / "kernels" / "zipsr_metal.metal"
# Standard transformer presets (2D SwiGLU) plus multi-arch moe-switch and unshrunk-vocab suites.
_SCALE_PRESETS: dict[str, tuple[int, int, int]] = {
    "124m": (15, 768, 2560),  # 123.9M params
    "500m": (30, 1024, 4096),  # 503.3M params
    "1.5b": (28, 1536, 8960),  # 1420.3M params
    "7b": (28, 3584, 18944),  # 7141.9M params
    "14b": (44, 5120, 13824),  # 13956.5M params
    "32b": (60, 5120, 27648),  # 31771.9M params
    "moe-switch": (8, 1024, 512),  # 839.4M params (64 experts + FP32 router)
    "1.5b-emb": (28, 1536, 8960),  # 1653.7M params (V=151,936 embedding)
    "3b-emb": (36, 2048, 9856),  # ~3.095B params (V=151,936 embedding)
    "7b-emb": (28, 3584, 18688),  # ~7.610B params (V=152,064 embedding)
}
_EMB_VOCAB_SIZES: dict[str, int] = {
    "1.5b-emb": 151936,
    "3b-emb": 151936,
    "7b-emb": 152064,
}
_VALID_BACKENDS = ("auto", "cpp_ext", "metal_py")
_VALID_EMB_MODES = ("fp32", "row_v_int8_m", "lazy_row_v_int8_m")


def _machine_info() -> dict[str, Any]:
    mx_mod: Any | None = None
    try:
        import mlx.core as mx

        mx_mod = mx
    except ImportError:
        mx_mod = None
    silicon = collect_silicon_metadata(mx_mod, backend_actual="cpu", metal_compile_path=None)
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "zipsr_mlx_version": __version__,
        "mlx_version": silicon["mlx_version"],
        "chip": silicon["chip"],
        "metal_arch": silicon["metal_arch"],
        "os_version": silicon["os_version"],
        "ram_gb": silicon["ram_gib"],
        "ram_gib": silicon["ram_gib"],
        "hardware_scope": HARDWARE_SCOPE,
    }


def _sysctl_str(key: str) -> str:
    import shutil

    bin_path = shutil.which("sysctl") or (
        "/usr/sbin/sysctl" if Path("/usr/sbin/sysctl").is_file() else "sysctl"
    )
    try:
        out = subprocess.check_output([bin_path, "-n", key], text=True, stderr=subprocess.DEVNULL)
        return out.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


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


def _preset_shapes(scale: str) -> list[tuple[str, tuple[int, ...]]]:
    nl, h, ffn = _SCALE_PRESETS[scale]
    if scale == "moe-switch":
        block_shapes: tuple[tuple[str, tuple[int, ...]], ...] = (
            ("q", (h, h)), ("k", (h, h)), ("v", (h, h)), ("o", (h, h)),
            ("router.gate", (64, h)), ("switch_mlp.gate_proj", (64, h, ffn)),
            ("switch_mlp.up_proj", (64, h, ffn)), ("switch_mlp.down_proj", (64, ffn, h)),
        )  # fmt: skip
        return [(f"l{i}.{tag}", sh) for i in range(nl) for tag, sh in block_shapes]
    block_shapes = (
        ("q", (h, h)), ("k", (h, h)), ("v", (h, h)), ("o", (h, h)),
        ("gate", (h, ffn)), ("up", (h, ffn)), ("down", (ffn, h)),
    )  # fmt: skip
    shapes: list[tuple[str, tuple[int, ...]]] = [
        (f"l{i}_{tag}", sh) for i in range(nl) for tag, sh in block_shapes
    ]
    if scale in _EMB_VOCAB_SIZES:
        shapes.append(("embed_tokens.weight", (_EMB_VOCAB_SIZES[scale], h)))
    return shapes


def _estimate_scale_gb(scale: str) -> float:
    total_params = sum(math.prod(sh) for _, sh in _preset_shapes(scale))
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


def _prepare_lazy_emb(
    grads: dict[str, Any], emb_state_mode: str, mx: Any
) -> tuple[np.ndarray, np.ndarray] | None:
    emb_key = "embed_tokens.weight"
    if emb_state_mode != "lazy_row_v_int8_m" or emb_key not in grads:
        return None
    emb_g = grads.pop(emb_key)
    vocab, hidden = int(emb_g.shape[0]), int(emb_g.shape[1])
    del emb_g
    tok_ids = np.arange(min(64, vocab), dtype=np.int64)
    g_rows = np.full((tok_ids.size, hidden), 0.01, dtype=np.float32)
    mx.eval(grads)
    return tok_ids, g_rows


def _run_bench_step(
    opt: Any,
    model: Any,
    grads: Any,
    mx: Any,
    lazy_emb: tuple[np.ndarray, np.ndarray] | None,
) -> float:
    t0 = time.perf_counter()
    opt.update(model, grads)
    mx.eval(model.parameters(), opt.state)
    if lazy_emb is not None:
        opt.apply_lazy_embedding_gradients(
            model, ("embed_tokens.weight",), lazy_emb[0], lazy_emb[1]
        )
    return (time.perf_counter() - t0) * 1000.0


def _build_bench_row(
    scale: str,
    total_params: int,
    times_ms: list[float],
    mem: tuple[float, float, float],
    meta: tuple[str, bool, str | None],
    ram_gb: float | None,
    *,
    emb_state_mode: str = "fp32",
    swap_before_mb: float = 0.0,
    swap_after_mb: float = 0.0,
    cache_limit_mb: int | None = None,
    metal_arch: str | None = None,
) -> dict[str, Any]:
    med_ms = float(np.median(times_ms))
    fair = evaluate_fair_validity(swap_before_mb, swap_after_mb, wired_limit_modified=False)
    row: dict[str, Any] = {
        "scale": scale, "params_m": round(total_params / 1e6, 1),
        "vocab_size": _EMB_VOCAB_SIZES.get(scale),
        "tier": classify_model_tier(total_params),
        "compute_dtype": "bfloat16",
        "optimizer_state_mode": emb_state_mode,
        "trainer_mode": "isolated_step",
        "grad_checkpoint": False,
        "grad_clip_norm": None,
        "qkv_fused": False,
        "same_framework_control_id": f"isolated:{scale}:fp32",
        "active_gib": round(mem[0], 3), "peak_gib": round(mem[1], 3), "cache_gib": round(mem[2], 3),
        "rss_gib": process_rss_gib(),
        "active_gb": round(mem[0], 3), "peak_gb": round(mem[1], 3),
        "peak_over_active": round(mem[1] / max(mem[0], 1e-6), 3),
        "cache_limit_mb": cache_limit_mb,
        "micro_loop_single_compile": False,
        "median_step_ms": round(med_ms, 2),
        "p95_step_ms": round(float(np.percentile(times_ms, 95)), 2),
        "bandwidth_gbs": round((float(total_params) * 8.125) / (max(med_ms, 1e-6) * 1e6), 2),
        "backend_requested": meta[0],
        "backend_actual": "cpp_ext" if meta[1] else "metal_py",
        "using_cpp_extension": bool(meta[1]), "metal_compile_path": meta[2],
        "metal_arch": metal_arch,
        "hardware_scope": HARDWARE_SCOPE,
        **fair,
    }  # fmt: skip
    if (warning := _ram_warning(scale, ram_gb)) is not None:
        row["warning"] = warning
    return row


def _bench_synthetic_scale(
    scale: str, ram_gb: float | None, *, cache_limit_mb: int | None = None,
    backend: str = "auto", emb_state_mode: str = "fp32",
) -> dict[str, Any]:  # fmt: skip
    import mlx.core as mx
    import mlx.nn as nn

    from ..optim.mlx_optimizer import ZipSRAdamWMLX

    _set_mlx_cache_limit(mx, cache_limit_mb)
    _clear_mlx_cache(mx)
    swap_before = read_macos_swap_used_mb()
    pair = _build_synth_pair(scale, mx, nn)
    lazy_emb = _prepare_lazy_emb(pair[1], emb_state_mode, mx)
    opt = ZipSRAdamWMLX(
        learning_rate=1e-4, use_cpp_extension=(backend != "metal_py"),
        emb_state_mode=emb_state_mode, use_batch_primitive=(backend != "metal_py"),
    )  # fmt: skip
    _run_bench_step(opt, pair[0], pair[1], mx, lazy_emb)
    _reset_mlx_peak(mx)
    times_ms = [_run_bench_step(opt, pair[0], pair[1], mx, lazy_emb) for _ in range(5)]
    mem = (_mlx_mem_gb(mx, "active"), _mlx_mem_gb(mx, "peak"), _mlx_mem_gb(mx, "cache"))
    use_ext = bool(getattr(opt, "using_cpp_extension", False))
    compile_path = probe_ext_capabilities().get("metal_compile_path") if use_ext else None
    del pair, opt
    gc.collect()
    _clear_mlx_cache(mx)
    return _build_bench_row(
        scale, sum(math.prod(sh) for _, sh in _preset_shapes(scale)), times_ms, mem,
        (backend, use_ext, compile_path), ram_gb, emb_state_mode=emb_state_mode,
        swap_before_mb=swap_before, swap_after_mb=read_macos_swap_used_mb(),
        cache_limit_mb=cache_limit_mb,
        metal_arch=collect_silicon_metadata(
            mx,
            backend_actual="cpp_ext" if use_ext else "metal_py",
            metal_compile_path=compile_path,
        )["metal_arch"],
    )  # fmt: skip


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
        f"| `{chip}` ({ram} GB) | `{row['scale']}` | `{row['tier']}` | "
        f"`{row['optimizer_state_mode']}` | {row['params_m']}M | {row['active_gib']} GiB | "
        f"{row['peak_gib']} GiB | {row['peak_over_active']}x | {row['swap_delta_mb']} MB | "
        f"{row['median_step_ms']} ms |"
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `zipsr-mlx-bench`."""
    ap = argparse.ArgumentParser(description="Benchmark ZipSR-MLX on Apple Silicon or CPU.")
    ap.add_argument("--cpu-selftest", action="store_true")
    ap.add_argument("--scales", default="")
    ap.add_argument("--backend", choices=_VALID_BACKENDS, default="auto")
    ap.add_argument("--emb-state-mode", choices=_VALID_EMB_MODES, default="fp32")
    ap.add_argument("--cache-limit-mb", type=int, default=None)
    ap.add_argument("--emit-leaderboard-row", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    add_plan_args(ap)
    args = ap.parse_args(argv)
    if args.plan_memory:
        return run_plan_cli(args, _parse_scales, _preset_shapes)
    if args.cache_limit_mb is not None and args.cache_limit_mb < 0:
        raise SystemExit(f"Invalid --cache-limit-mb: {args.cache_limit_mb} (must be >= 0)")
    if args.backend == "cpp_ext":
        try:
            try_load_cpp_extension(strict=True)
        except RuntimeError as exc:
            print(f"ERROR: --backend cpp_ext unavailable: {exc}", file=sys.stderr)
            return 2

    payload: dict[str, Any] = {"machine": _machine_info(), "hardware_scope": HARDWARE_SCOPE}
    if args.cache_limit_mb is not None:
        payload["cache_limit_mb"] = int(args.cache_limit_mb)
    if args.cpu_selftest or not args.scales:
        payload["cpu_selftest"] = _run_cpu_selftest()
    if args.scales:
        scales = _parse_scales(args.scales)
        rows = [
            _bench_synthetic_scale(
                s, payload["machine"]["ram_gb"], cache_limit_mb=args.cache_limit_mb,
                backend=args.backend, emb_state_mode=args.emb_state_mode,
            )
            for s in scales
        ]  # fmt: skip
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
