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
"""Build helper for the ZipSR-MLX C++ Primitive extension on macOS (Apple Silicon)."""

from __future__ import annotations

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
    ]
    mlx_cmake_dir = Path(mlx_dir) / "share" / "cmake" / "MLX"
    if (mlx_cmake_dir / "MLXConfig.cmake").is_file():
        cmd.append(f"-DMLX_DIR={mlx_cmake_dir}")
    return cmd


def build_extension() -> None:
    if platform.system() != "Darwin":
        raise SystemExit("zipsr_mlx_ext requires macOS (Apple Silicon + Metal 3.1).")
    allow_runtime_metal = _allow_runtime_metal_compile_from_env()
    missing = _probe_build_prereqs(allow_runtime_metal_compile=allow_runtime_metal)
    if missing:
        raise SystemExit(f"M4_CPP_BUILD_BLOCKED: missing build prerequisites: {', '.join(missing)}")
    cpp_dir = Path(__file__).resolve().parent
    build_dir = cpp_dir / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    cmake_prefix = subprocess.check_output(
        [
            sys.executable,
            "-c",
            (
                "import pathlib, mlx.core as mx, nanobind; "
                "print(str(pathlib.Path(mx.__file__).resolve().parent) + ';' + nanobind.cmake_dir())"
            ),
        ],
        text=True,
    ).strip()
    mlx_dir, nb_dir = cmake_prefix.split(";")
    env = os.environ.copy()
    runtime_flag = "ON" if allow_runtime_metal else "OFF"
    subprocess.check_call(
        _build_cmake_configure_cmd(
            cpp_dir,
            build_dir,
            mlx_dir,
            nb_dir,
            allow_runtime_metal=allow_runtime_metal,
        ),
        env=env,
    )
    subprocess.check_call(["cmake", "--build", str(build_dir), "--parallel"], env=env)
    print(
        f"Built zipsr_mlx_ext (Path A .metallib if Xcode CLI present, "
        f"else Path B runtime Metal={runtime_flag}) in {build_dir}"
    )


if __name__ == "__main__":
    build_extension()
