# Copyright 2026 A2O Labs (Apache-2.0).
"""Boundary tests for C++ extension setup.py prerequisites and _ext_loader ABI guard."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

from conftest import SRC_ROOT
from zipsr_mlx.kernels import _ext_loader as loader


def _load_setup_module() -> object:
    setup_path = SRC_ROOT / "kernels" / "cpp_primitive" / "setup.py"
    spec = importlib.util.spec_from_file_location("zipsr_cpp_setup_boundary", setup_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_setup_cmake_configure_cmd_and_artifact_install(tmp_path: Path) -> None:
    """Verify CMake configure args (RPATH/version/MLX_DIR) and artifact installation."""
    mod = _load_setup_module()
    cpp_dir = SRC_ROOT / "kernels" / "cpp_primitive"
    mlx_no_cfg = tmp_path / "mlx_no_cfg"
    mlx_no_cfg.mkdir()
    cmd_off = mod._build_cmake_configure_cmd(  # type: ignore[attr-defined]
        cpp_dir,
        tmp_path / "build",
        str(mlx_no_cfg),
        "/opt/nb",
        allow_runtime_metal=False,
        mlx_version="0.33.0",
    )
    assert f"-DPython_EXECUTABLE={sys.executable}" in cmd_off
    assert "-DZIPSR_ALLOW_RUNTIME_METAL_COMPILE=OFF" in cmd_off
    assert f"-DMLX_LIB_DIR={mlx_no_cfg / 'lib'}" in cmd_off
    assert "-DZIPSR_COMPILED_MLX_VERSION=0.33.0" in cmd_off
    assert not any(a.startswith("-DMLX_DIR=") for a in cmd_off)

    mlx_cfg = tmp_path / "mlx_cfg"
    cmake_dir = mlx_cfg / "share" / "cmake" / "MLX"
    cmake_dir.mkdir(parents=True)
    (cmake_dir / "MLXConfig.cmake").write_text("# cmake config\n", encoding="utf-8")
    cmd_on = mod._build_cmake_configure_cmd(  # type: ignore[attr-defined]
        cpp_dir, tmp_path / "build", str(mlx_cfg), "/opt/nb", allow_runtime_metal=True
    )
    assert f"-DMLX_DIR={cmake_dir}" in cmd_on

    bdir, tdir = tmp_path / "bdir", tmp_path / "tdir"
    bdir.mkdir()
    (bdir / "zipsr_mlx_ext.cpython-312-darwin.so").write_bytes(b"so")
    (bdir / "zipsr_metal.metallib").write_bytes(b"lib")
    installed = mod._install_built_artifacts(bdir, tdir)  # type: ignore[attr-defined]
    assert len(installed) == 2
    assert (tdir / "zipsr_metal.metallib").is_file()
    with pytest.raises(SystemExit, match="requires mlx >= 0.31"):
        mod._check_min_mlx_version("0.30.6")  # type: ignore[attr-defined]
    mod._check_min_mlx_version("0.31.0")  # type: ignore[attr-defined]
    mod._check_min_mlx_version("0.33.0")  # type: ignore[attr-defined]


def test_setup_probe_and_ext_loader_abi_guard(
    mlx_cpu_backend: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify setup.py xcrun fallback and _ext_loader minor-version ABI mismatch handling."""
    # antimock-boundary: PLATFORM_PROBE
    # antimock-boundary: OPTIONAL_IMPORT
    mod = _load_setup_module()
    monkeypatch.setattr(mod.shutil, "which", lambda _name: "/usr/bin/cmake")  # type: ignore[attr-defined]

    def _run_no_xcrun(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 1 if cmd[0] == "xcrun" else 0, "", "")

    monkeypatch.setattr(mod.subprocess, "run", _run_no_xcrun)  # type: ignore[attr-defined]
    assert mod._probe_build_prereqs(allow_runtime_metal_compile=True) == []  # type: ignore[attr-defined]
    assert mod._probe_build_prereqs(allow_runtime_metal_compile=False) == [  # type: ignore[attr-defined]
        "xcrun-metal-sdk:metal",
        "xcrun-metal-sdk:metallib",
    ]
    monkeypatch.setenv("ZIPSR_ALLOW_RUNTIME_METAL_COMPILE", "0")
    assert mod._allow_runtime_metal_compile_from_env() is False  # type: ignore[attr-defined]

    class _AbiProbeModule:
        def compiled_mlx_version(self) -> str:
            return "0.31.0"

    sys.modules["mlx.core"].__version__ = "0.33.0"  # type: ignore[attr-defined]
    loader._WARNED_ABI_KEYS.clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert loader._check_mlx_abi(_AbiProbeModule(), strict=False) is False
    assert any(issubclass(w.category, RuntimeWarning) for w in caught)
    with pytest.raises(RuntimeError, match="ABI mismatch"):
        loader._check_mlx_abi(_AbiProbeModule(), strict=True)
    sys.modules["mlx.core"].__version__ = "0.31.5"  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError, match="ABI mismatch"):
        loader._check_mlx_abi(_AbiProbeModule(), strict=True)
    sys.modules["mlx.core"].__version__ = "0.31.0"  # type: ignore[attr-defined]
    assert loader._check_mlx_abi(_AbiProbeModule(), strict=True) is True
    assert loader.try_load_cpp_extension(strict=False) is None
    with pytest.raises(RuntimeError, match="unavailable"):
        loader.try_load_cpp_extension(strict=True)
