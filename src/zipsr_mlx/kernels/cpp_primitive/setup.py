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
"""Build helper for the ZipSR-MLX C++26 Primitive extension on macOS (Apple Silicon)."""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def _allow_runtime_metal_compile_from_env() -> bool:
    raw = os.environ.get("ZIPSR_ALLOW_RUNTIME_METAL_COMPILE")
    if raw is None:
        return True
    return raw.strip().lower() not in ("0", "off", "false", "no")


def _force_runtime_metal_compile_from_env() -> bool:
    raw = os.environ.get("ZIPSR_FORCE_RUNTIME_METAL_COMPILE")
    if raw is None:
        return False
    return raw.strip().lower() in ("1", "true", "on", "yes")


def _probe_build_prereqs(allow_runtime_metal_compile: bool = True) -> list[str]:
    missing: list[str] = []
    if shutil.which("cmake") is None:
        missing.append("cmake")
    missing_metal_tools: list[str] = []
    for tool in ("metal", "metallib"):
        try:
            proc = subprocess.run(
                ["xcrun", "-sdk", "macosx", "--find", tool],
                capture_output=True,
                text=True,
                check=False,
            )
            found = proc.returncode == 0
        except OSError:
            found = False
        if not found:
            missing_metal_tools.append(f"xcrun-metal-sdk:{tool}")
    if missing_metal_tools:
        if allow_runtime_metal_compile:
            print(
                "Path B enabled: Xcode metal/metallib CLI unavailable "
                f"({', '.join(missing_metal_tools)}); will copy zipsr_metal.metal "
                "for runtime safe+precise compilation."
            )
        else:
            missing.extend(missing_metal_tools)
    for mod in ("mlx.core", "nanobind"):
        proc = subprocess.run(
            [sys.executable, "-c", f"import {mod}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            missing.append(f"python-module:{mod}")
    return missing


def _build_cmake_configure_cmd(
    cpp_dir: Path,
    build_dir: Path,
    mlx_dir: str,
    nb_dir: str,
    *,
    allow_runtime_metal: bool,
    force_runtime_metal: bool = False,
    mlx_version: str = "unknown",
) -> list[str]:
    runtime_flag = "ON" if allow_runtime_metal else "OFF"
    cmd = [
        "cmake",
        "-S",
        str(cpp_dir),
        "-B",
        str(build_dir),
        f"-DPython_EXECUTABLE={sys.executable}",
        f"-DCMAKE_PREFIX_PATH={mlx_dir};{nb_dir}",
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DZIPSR_ALLOW_RUNTIME_METAL_COMPILE={runtime_flag}",
        f"-DMLX_LIB_DIR={Path(mlx_dir) / 'lib'}",
        f"-DZIPSR_COMPILED_MLX_VERSION={mlx_version}",
    ]
    if force_runtime_metal:
        cmd.append("-DZIPSR_FORCE_RUNTIME_METAL_COMPILE=ON")
    mlx_cmake_dir = Path(mlx_dir) / "share" / "cmake" / "MLX"
    if (mlx_cmake_dir / "MLXConfig.cmake").is_file():
        cmd.append(f"-DMLX_DIR={mlx_cmake_dir}")
    return cmd


def _install_built_artifacts(build_dir: Path, target_dir: Path) -> list[Path]:
    so_files = sorted(build_dir.glob("zipsr_mlx_ext*.so"))
    if not so_files:
        raise SystemExit(f"Build completed but no zipsr_mlx_ext*.so found in {build_dir}")
    installed: list[Path] = []
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        for src in so_files:
            dst = target_dir / src.name
            shutil.copy2(src, dst)
            installed.append(dst)
        for asset in (
            "zipsr_metal.metallib",
            "zipsr_metal.metal",
            "zipsr_metal_emb.metal",
            "zipsr_metal_ext.metal",
            "zipsr_metal_muon_wb.metal",
        ):
            src_asset = build_dir / asset
            if src_asset.is_file():
                dst_asset = target_dir / asset
                shutil.copy2(src_asset, dst_asset)
                installed.append(dst_asset)
    except PermissionError as exc:
        raise SystemExit(
            f"Permission denied installing into {target_dir}; "
            "re-run with `--target-dir <writable-dir>`."
        ) from exc
    return installed


def _probe_mlx_and_nanobind_paths() -> tuple[str, str, str]:
    probe = subprocess.check_output(
        [
            sys.executable,
            "-c",
            (
                "import pathlib, mlx.core as mx, nanobind; "
                "print(str(pathlib.Path(mx.__file__).resolve().parent) + ';' + "
                "nanobind.cmake_dir() + ';' + str(getattr(mx, '__version__', 'unknown')))"
            ),
        ],
        text=True,
    ).strip()
    mlx_dir, nb_dir, mlx_ver = probe.split(";")
    return mlx_dir, nb_dir, mlx_ver


def _check_min_mlx_version(mlx_version: str) -> None:
    """Fail fast with actionable guidance when mlx < 0.31 lacks get_command_encoder."""
    parts: list[int] = []
    for tok in str(mlx_version).split(".")[:2]:
        digits = "".join(ch for ch in tok if ch.isdigit())
        if not digits:
            return
        parts.append(int(digits))
    if len(parts) == 2 and tuple(parts) < (0, 31):
        raise SystemExit(
            f"C++26 extension requires mlx >= 0.31 (found mlx=={mlx_version}); "
            "mlx 0.30.x uses pure-Python metal_py fallback automatically."
        )


def _run_cmake_build(
    target_dir: Path, allow_runtime_metal: bool, force_runtime_metal: bool = False
) -> list[Path]:
    cpp_dir = Path(__file__).resolve().parent
    build_dir = cpp_dir / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    mlx_dir, nb_dir, mlx_ver = _probe_mlx_and_nanobind_paths()
    _check_min_mlx_version(mlx_ver)
    env = os.environ.copy()
    subprocess.check_call(
        _build_cmake_configure_cmd(
            cpp_dir, build_dir, mlx_dir, nb_dir,
            allow_runtime_metal=allow_runtime_metal,
            force_runtime_metal=force_runtime_metal,
            mlx_version=mlx_ver,
        ),
        env=env,
    )  # fmt: skip
    subprocess.check_call(["cmake", "--build", str(build_dir), "--parallel"], env=env)
    return _install_built_artifacts(build_dir, target_dir)


def build_extension(argv: list[str] | None = None) -> None:
    if sys.version_info < (3, 10):  # noqa: UP036
        raise SystemExit("zipsr_mlx_ext requires Python >= 3.10.")
    if platform.system() != "Darwin":
        raise SystemExit("zipsr_mlx_ext requires macOS (Apple Silicon + Metal 3.1).")
    ap = argparse.ArgumentParser(description="Build and install zipsr_mlx_ext C++26 extension.")
    ap.add_argument("--target-dir", type=Path, default=Path(__file__).resolve().parents[1])
    args = ap.parse_args(argv)
    allow_runtime_metal = _allow_runtime_metal_compile_from_env()
    force_runtime_metal = _force_runtime_metal_compile_from_env()
    missing = _probe_build_prereqs(allow_runtime_metal_compile=allow_runtime_metal)
    if missing:
        raise SystemExit(f"M4_CPP_BUILD_BLOCKED: missing build prerequisites: {', '.join(missing)}")
    installed = _run_cmake_build(
        args.target_dir.resolve(), allow_runtime_metal, force_runtime_metal=force_runtime_metal
    )
    print("Installed zipsr_mlx_ext artifacts:", ", ".join(str(p) for p in installed))


if __name__ == "__main__":
    build_extension()
