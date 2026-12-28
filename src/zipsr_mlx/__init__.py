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
"""ZipSR-MLX: masterless BF16 + 4-bit AdamW and INT8-UE8M0 Muon for Apple Silicon MLX."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .core.memory_plan import MemoryPlan as MemoryPlan
    from .core.memory_plan import plan_memory as plan_memory
    from .core.oracle import step_adamw_cpu_ref as step_adamw_cpu_ref
    from .core.oracle import (
        step_muon_bf16_sr_writeback_cpu_ref as step_muon_bf16_sr_writeback_cpu_ref,
    )
    from .core.oracle import step_muon_int8_cpu_ref as step_muon_int8_cpu_ref
    from .core.policy import StepScalars as StepScalars
    from .core.policy import ZipSRConfig as ZipSRConfig
    from .core.policy import compute_step_scalars as compute_step_scalars
    from .core.policy import is_fp32_island as is_fp32_island
    from .kernels.metal_dispatch import metal_kernels_available as metal_kernels_available
    from .optim.adamw import ZipSRAdamW as ZipSRAdamW
    from .optim.mlx_optimizer import ZipSRAdamWMLX as ZipSRAdamWMLX
    from .optim.muon import ZipSRMuon as ZipSRMuon
    from .optim.muon import ZipSRMuonConfig as ZipSRMuonConfig
    from .optim.muon import is_muon_2d_param as is_muon_2d_param
    from .optim.muon import polar_express_ortho as polar_express_ortho

__version__ = "0.2.3"

_PUBLIC_EXPORTS: dict[str, tuple[str, str]] = {
    "MemoryPlan": (".core.memory_plan", "MemoryPlan"),
    "StepScalars": (".core.policy", "StepScalars"),
    "ZipSRAdamW": (".optim.adamw", "ZipSRAdamW"),
    "ZipSRAdamWMLX": (".optim.mlx_optimizer", "ZipSRAdamWMLX"),
    "ZipSRConfig": (".core.policy", "ZipSRConfig"),
    "ZipSRMuon": (".optim.muon", "ZipSRMuon"),
    "ZipSRMuonConfig": (".optim.muon", "ZipSRMuonConfig"),
    "compute_step_scalars": (".core.policy", "compute_step_scalars"),
    "is_fp32_island": (".core.policy", "is_fp32_island"),
    "is_muon_2d_param": (".optim.muon", "is_muon_2d_param"),
    "metal_kernels_available": (".kernels.metal_dispatch", "metal_kernels_available"),
    "plan_memory": (".core.memory_plan", "plan_memory"),
    "polar_express_ortho": (".optim.muon", "polar_express_ortho"),
    "step_adamw_cpu_ref": (".core.oracle", "step_adamw_cpu_ref"),
    "step_muon_bf16_sr_writeback_cpu_ref": (".core.oracle", "step_muon_bf16_sr_writeback_cpu_ref"),
    "step_muon_int8_cpu_ref": (".core.oracle", "step_muon_int8_cpu_ref"),
}

__all__ = sorted(["__version__", *_PUBLIC_EXPORTS.keys()])


def __getattr__(name: str) -> Any:
    spec = _PUBLIC_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    val = getattr(importlib.import_module(mod_name, __name__), attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(__all__)
