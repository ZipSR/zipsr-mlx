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
"""Minimal build helper for the ZipSR-MLX C++ Primitive extension on macOS."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path


def build_extension() -> None:
    if platform.system() != "Darwin":
        raise SystemExit("zipsr_mlx_ext requires macOS (Apple Silicon + Metal 3.1).")
    cpp_dir = Path(__file__).resolve().parent
    build_dir = cpp_dir / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    cmake_prefix = subprocess.check_output(
        [
            sys.executable,
            "-c",
            "import mlx, nanobind; print(mlx.__file__ + ';' + nanobind.cmake_dir())",
        ],
        text=True,
    ).strip()
    mlx_file, nb_dir = cmake_prefix.split(";")
    mlx_dir = str(Path(mlx_file).resolve().parent)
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
    print(f"Built zipsr_mlx_ext in {build_dir}")


if __name__ == "__main__":
    build_extension()
