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
"""Layer 2: drop-in MLX optimizers built on ZipSR-MLX Metal kernels."""

from __future__ import annotations

from .adamw import ZipSRAdamW
from .checkpoint_io import (
    PAGE_ALIGN_BYTES,
    TENSOR_ALIGN_BYTES,
    AlignedMmapCheckpoint,
    compute_weights_sha256,
    load_aligned_safetensors_mmap,
    save_aligned_safetensors,
    validate_mmap_shard_alignment,
)
from .mlx_optimizer import ZipSRAdamWMLX
from .muon import ZipSRMuon, ZipSRMuonConfig, is_muon_2d_param, polar_express_ortho

__all__ = [
    "AlignedMmapCheckpoint",
    "PAGE_ALIGN_BYTES",
    "TENSOR_ALIGN_BYTES",
    "ZipSRAdamW",
    "ZipSRAdamWMLX",
    "ZipSRMuon",
    "ZipSRMuonConfig",
    "compute_weights_sha256",
    "is_muon_2d_param",
    "load_aligned_safetensors_mmap",
    "polar_express_ortho",
    "save_aligned_safetensors",
    "validate_mmap_shard_alignment",
]
