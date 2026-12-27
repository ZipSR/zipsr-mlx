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


def _probe_build_prereqs() -> list[str]:
    missing: list[str] = []
    if shutil.which("cmake") is None:
        missing.append("cmake")
    for tool in ("metal", "metallib"):
        proc = subprocess.run(
            ["xcrun", "-sdk", "macosx", "--find", tool],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            missing.append(f"xcrun-metal-sdk:{tool}")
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


def build_extension() -> None:
    if platform.system() != "Darwin":
        raise SystemExit("zipsr_mlx_ext requires macOS (Apple Silicon + Metal 3.1).")
    missing = _probe_build_prereqs()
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
    subprocess.check_call(
        [
            "cmake",
            "-S",
            str(cpp_dir),
            "-B",
            str(build_dir),
            f"-DCMAKE_PREFIX_PATH={mlx_dir};{nb_dir}",
            "-DCMAKE_BUILD_TYPE=Release",
        ],
        env=env,
    )
    subprocess.check_call(["cmake", "--build", str(build_dir), "--parallel"], env=env)
    print(f"Built zipsr_mlx_ext and colocated zipsr_metal.metallib in {build_dir}")


if __name__ == "__main__":
    build_extension()
