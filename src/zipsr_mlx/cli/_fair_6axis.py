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
"""Shared 6-axis Apple Silicon fair benchmark helpers (Wave 2F protocol)."""

from __future__ import annotations

import json
import platform
import re
import resource
import shutil
import subprocess
from pathlib import Path
from typing import Any

HARDWARE_SCOPE = "universal_apple_silicon_m1_to_m6"
MAX_DELTA_VAL_LOSS_NATS = 0.010
LONG_HORIZON_MIN_STEPS = 2000
LONG_HORIZON_MIN_SEEDS = 2
_SWAP_USED_RE = re.compile(r"used\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGkmg]?)")


def classify_model_tier(total_params: int) -> str:
    """Map total parameter count to canonical 6-axis tier label."""
    if total_params < 1_000_000_000:
        return "Tier-S"
    if total_params < 4_000_000_000:
        return "Tier-M"
    if total_params < 16_000_000_000:
        return "Tier-L"
    return "Tier-XL"


def validate_model_vocab_unshrunk(
    config_path: Path, model_vocab_size: int | None
) -> tuple[int, bool]:
    """Read config.json vocab_size and fail closed on missing or shrunk embeddings."""
    if not config_path.is_file():
        raise ValueError(f"Missing model config.json for vocab check: {config_path}")
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    raw_vocab = cfg.get("vocab_size")
    if isinstance(raw_vocab, bool) or not isinstance(raw_vocab, int) or raw_vocab <= 0:
        raise ValueError(f"Invalid vocab_size in {config_path}: {raw_vocab!r}")
    if model_vocab_size is not None and int(model_vocab_size) != raw_vocab:
        raise ValueError(
            f"Shrunk or mismatched embedding vocab detected: model={model_vocab_size} "
            f"vs config.json={raw_vocab} (fail-closed)."
        )
    return raw_vocab, False


def parse_macos_swapusage(raw: str) -> float:
    """Parse ``sysctl vm.swapusage`` output and return used swap in MiB."""
    match = _SWAP_USED_RE.search(raw)
    if not match:
        raise ValueError(f"Unparseable vm.swapusage output: {raw!r}")
    val = float(match.group(1))
    unit = match.group(2).upper()
    if unit == "G":
        return round(val * 1024.0, 4)
    if unit == "K":
        return round(val / 1024.0, 4)
    return round(val, 4)


def _sysctl_bin() -> str:
    return shutil.which("sysctl") or (
        "/usr/sbin/sysctl" if Path("/usr/sbin/sysctl").is_file() else "sysctl"
    )


def read_macos_swap_used_mb() -> float:
    """Query macOS ``sysctl -n vm.swapusage`` used MiB (returns 0.0 on non-macOS)."""
    if platform.system() != "Darwin":
        return 0.0
    try:
        out = subprocess.check_output(
            [_sysctl_bin(), "-n", "vm.swapusage"], text=True, stderr=subprocess.DEVNULL
        )
        return parse_macos_swapusage(out)
    except (OSError, subprocess.CalledProcessError, ValueError):
        return 0.0


def process_rss_gib() -> float:
    """Return peak process RSS in GiB across Darwin (bytes) and Linux (KiB)."""
    rss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    divisor = (1024.0**3) if platform.system() == "Darwin" else (1024.0**2)
    return round(rss / divisor, 4)


def evaluate_fair_validity(
    swap_used_before_mb: float,
    swap_used_after_mb: float,
    *,
    wired_limit_modified: bool,
) -> dict[str, Any]:
    """Evaluate Axis 3 zero-swap & unmodified-wired-limit hard validity gate."""
    delta = round(float(swap_used_after_mb) - float(swap_used_before_mb), 4)
    swap_zero_pass = delta <= 0.0
    return {
        "swap_used_before_mb": round(float(swap_used_before_mb), 4),
        "swap_used_after_mb": round(float(swap_used_after_mb), 4),
        "swap_delta_mb": delta,
        "swap_zero_pass": swap_zero_pass,
        "wired_limit_modified": bool(wired_limit_modified),
        "fair_valid": bool(swap_zero_pass and not wired_limit_modified),
    }


def _tail_slope_non_divergent(vals: list[float]) -> bool:
    if len(vals) < 2:
        return True
    tail_len = max(2, (len(vals) + 3) // 4)
    tail = vals[-tail_len:]
    n = len(tail)
    mean_x = (n - 1) / 2.0
    mean_y = sum(tail) / float(n)
    num = sum((i - mean_x) * (y - mean_y) for i, y in enumerate(tail))
    den = sum((i - mean_x) ** 2 for i in range(n))
    slope = (num / den) if den > 0.0 else 0.0
    return slope <= 1e-4


def evaluate_convergence_metrics(
    val_curve: list[dict[str, Any]],
    *,
    baseline_final_val_loss: float | None,
    target_val_loss: float | None,
    steps: int,
    seeds: int,
) -> dict[str, Any]:
    """Compute Axis 4 convergence scope/slope and Axis 5 TTQ wall-clock seconds."""
    losses = [float(p["val_loss"]) for p in val_curve]
    final_loss = losses[-1] if losses else None
    delta_nats = (
        round(final_loss - float(baseline_final_val_loss), 6)
        if (final_loss is not None and baseline_final_val_loss is not None)
        else None
    )
    delta_pass = (delta_nats <= MAX_DELTA_VAL_LOSS_NATS) if delta_nats is not None else None
    ttq_wall_s: float | None = None
    if target_val_loss is not None:
        for entry in val_curve:
            if float(entry["val_loss"]) <= float(target_val_loss):
                ttq_wall_s = round(float(entry["wall_s"]), 4)
                break
    eligible = steps >= LONG_HORIZON_MIN_STEPS and seeds >= LONG_HORIZON_MIN_SEEDS
    return {
        "val_curve": val_curve,
        "final_delta_val_loss_nats": delta_nats,
        "delta_val_loss_pass": delta_pass,
        "tail_quarter_slope_non_divergent": _tail_slope_non_divergent(losses),
        "convergence_scope": "long_horizon_eligible" if eligible else "smoke_validation_curve",
        "ttq_wall_s": ttq_wall_s,
    }


def _sysctl_str(key: str) -> str:
    try:
        out = subprocess.check_output(
            [_sysctl_bin(), "-n", key], text=True, stderr=subprocess.DEVNULL
        )
        return out.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _read_os_version() -> str:
    if platform.system() == "Darwin":
        try:
            out = subprocess.check_output(
                ["sw_vers", "-productVersion"], text=True, stderr=subprocess.DEVNULL
            )
            return out.strip()
        except (OSError, subprocess.CalledProcessError):
            return platform.mac_ver()[0] or platform.release()
    return platform.release()


def _extract_arch_from_owner(owner: Any) -> str | None:
    fn = getattr(owner, "device_info", None) if owner is not None else None
    if not callable(fn):
        return None
    try:
        info = fn()
    except Exception:
        return None
    arch = info.get("architecture") if isinstance(info, dict) else None
    return str(arch) if arch else None


def _read_metal_arch(mx: Any | None) -> str | None:
    if mx is None:
        return None
    for owner in (getattr(mx, "metal", None), mx):
        arch = _extract_arch_from_owner(owner)
        if arch is not None:
            return arch
    return None


def collect_silicon_metadata(
    mx: Any | None,
    *,
    backend_actual: str,
    metal_compile_path: str | None,
) -> dict[str, Any]:
    """Collect Axis 6 cross-generation Apple Silicon transparency fields (zero PII)."""
    raw_mem = _sysctl_str("hw.memsize")
    ram_gib = round(int(raw_mem) / (1024.0**3), 1) if raw_mem.isdigit() else None
    return {
        "chip": _sysctl_str("machdep.cpu.brand_string"),
        "metal_arch": _read_metal_arch(mx),
        "os_version": _read_os_version(),
        "ram_gib": ram_gib,
        "mlx_version": str(getattr(mx, "__version__", "unknown")) if mx is not None else None,
        "backend_actual": backend_actual,
        "metal_compile_path": metal_compile_path,
        "hardware_scope": HARDWARE_SCOPE,
    }
