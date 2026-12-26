# Copyright 2026 A2O Labs (Apache-2.0).
"""Shared test helpers and canonical repository root lookup."""

from __future__ import annotations

from pathlib import Path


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
