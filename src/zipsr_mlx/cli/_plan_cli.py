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
"""Isolated CLI helper for `zipsr-mlx-bench --plan-memory` (zero mlx import)."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable

from ..core.memory_plan import plan_memory


def add_plan_args(ap: argparse.ArgumentParser) -> None:
    """Attach static memory-planning flags without inflating bench.main locals."""
    ap.add_argument("--plan-memory", action="store_true")
    ap.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw")
    ap.add_argument(
        "--trainer-mode", choices=("isolated_step", "p1a", "p1b"), default="isolated_step"
    )
    ap.add_argument("--budget-gb", type=float, default=None)
    ap.add_argument("--lazy-experts", action="store_true")


def run_plan_cli(
    args: argparse.Namespace,
    parse_scales: Callable[[str], list[str]],
    preset_shapes: Callable[[str], list[tuple[str, tuple[int, ...]]]],
) -> int:
    """Execute pure-CPU static memory plan and emit JSON (zero mlx allocation)."""
    scales = (
        parse_scales(args.scales) if args.scales else ["500m", "1.5b", "1.5b-emb", "moe-switch"]
    )
    budget_b = int(args.budget_gb * (1024**3)) if args.budget_gb is not None else None
    if budget_b is not None and budget_b <= 0:
        raise SystemExit(f"Invalid --budget-gb: {args.budget_gb} (must be > 0)")
    plans = [
        {
            "scale": s,
            **plan_memory(
                preset_shapes(s),
                optimizer=args.optimizer,
                emb_state_mode=args.emb_state_mode,
                trainer_mode=args.trainer_mode,
                budget_bytes=budget_b,
                lazy_experts=bool(args.lazy_experts),
            ).to_dict(),
        }
        for s in scales
    ]
    text = json.dumps({"memory_plans": plans}, indent=2) + "\n"
    if args.out is not None:
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0
