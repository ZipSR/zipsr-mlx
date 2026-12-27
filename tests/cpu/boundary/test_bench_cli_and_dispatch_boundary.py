# Copyright 2026 A2O Labs (Apache-2.0).
"""Boundary tests for CLI bench backend flags and metal_dispatch compile_options fallback."""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import pytest

from zipsr_mlx.cli import bench as bench_mod
from zipsr_mlx.kernels import metal_dispatch as md


def test_bench_cli_cpu_selftest_presets_and_fail_closed_cpp_ext(tmp_path: Path) -> None:
    """Verify --cpu-selftest, multi-arch presets, negative cache error, and cpp_ext rc=2."""
    out_file = tmp_path / "bench_cpu.json"
    rc = bench_mod.main(["--cpu-selftest", "--out", str(out_file)])
    assert rc == 0
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert payload["cpu_selftest"]["ok"] is True
    assert payload["cpu_selftest"]["metal_static_check"]["ok"] is True
    assert "moe-switch" in bench_mod._SCALE_PRESETS
    assert "1.5b-emb" in bench_mod._SCALE_PRESETS
    assert bench_mod._parse_scales("moe-switch, 1.5b-emb") == ["moe-switch", "1.5b-emb"]
    with pytest.raises(SystemExit):
        bench_mod._parse_scales("unknown-scale")
    with pytest.raises(SystemExit):
        bench_mod.main(["--cache-limit-mb", "-1"])
    rc_ext = bench_mod.main(["--backend", "cpp_ext"])
    assert rc_ext == 2


def test_metal_dispatch_warns_when_compile_options_unsupported(
    mlx_cpu_backend: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify single RuntimeWarning when metal_kernel rejects compile_options."""
    # antimock-boundary: OPTIONAL_IMPORT
    md._KERNEL_CACHE.clear()
    md._WARNED_NO_COMPILE_OPTIONS = False
    seen: list[dict[str, object]] = []

    def _legacy_kernel(**kwargs: object) -> object:
        if "compile_options" in kwargs:
            raise TypeError("unexpected keyword argument 'compile_options'")
        seen.append(dict(kwargs))
        return lambda **_lkw: ()

    monkeypatch.setattr(sys.modules["mlx.core"].fast, "metal_kernel", _legacy_kernel)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        md._compile_cached("boundary_k1", ["a"], ["b"], "return;")
        md._compile_cached("boundary_k2", ["a"], ["b"], "return;")
    assert len(seen) == 2
    assert len([w for w in caught if issubclass(w.category, RuntimeWarning)]) == 1
