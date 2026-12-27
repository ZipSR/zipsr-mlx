# Copyright 2026 A2O Labs (Apache-2.0).
"""Shared CPU test fixtures backed by the real-arithmetic NumPy oracle backend."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from _mlx_numpy_backend import CpuMlxBackend, install_cpu_mlx_backend


def repo_root() -> Path:
    """Locate repository root by walking upward for pyproject.toml."""
    cur = Path(__file__).resolve().parent
    for parent in (cur, *cur.parents):
        if (parent / "pyproject.toml").is_file():
            return parent
    raise RuntimeError("Could not locate repository root (pyproject.toml)")


REPO_ROOT = repo_root()
SRC_ROOT = REPO_ROOT / "src" / "zipsr_mlx"
GOLDEN_PATH = REPO_ROOT / "tests" / "fixtures" / "golden_vectors.json"
METAL_PATH = SRC_ROOT / "kernels" / "zipsr_metal.metal"


@pytest.fixture
def mlx_cpu_backend() -> Iterator[CpuMlxBackend]:
    """Provide an isolated real-arithmetic CPU MLX backend for tests."""
    with install_cpu_mlx_backend() as backend:
        yield backend
