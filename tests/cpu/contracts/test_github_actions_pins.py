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
"""CPU contract tests for GitHub Actions SHA pinning and Apache-2.0 source headers."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_github_actions_pins.py"


def _load_mod(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_accepts_40_hex_local_docker_and_block_scalar_run_forms() -> None:
    mod = _load_mod(SCRIPT_PATH, "check_github_actions_pins")
    good_yaml = """
jobs:
  test:
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
      - uses: "actions/setup-python@6d4fd22b20465ccc0f7354476588e8df7c9ca0e0"
      - uses: ./local-action
      - uses: docker://alpine@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
      - name: Ignore uses inside run block scalar with comment
        run: | # inline comment on block header
          uses: some/example@v1
      - name: Ignore uses inside run block scalar with indent indicator
        run: |2
          uses: another/example@v2
"""
    assert mod.scan_workflow_text(good_yaml, source="good.yml") == []


def test_rejects_mutable_tags_and_yaml_bypasses() -> None:
    mod = _load_mod(SCRIPT_PATH, "check_github_actions_pins")
    bad_yaml = """
jobs:
  test:
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@main
      - uses: actions/cache@55cc8345863c
      - uses: actions/labeler@BF12E9B00B37C5C0CA2B87B79B2DAF7891DBDA13
      - uses: docker://alpine:3.20
      - uses: actions/attest
      - uses:
          actions/checkout@v4
      - uses: >-
          actions/setup-python@main
      - { uses: pypa/gh-action-pypi-publish@unstable }
      - uses: docker://alpine:latest @sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
"""
    errors = mod.scan_workflow_text(bad_yaml, source="bad.yml")
    assert len(errors) == 10, errors


def test_all_repo_workflows_strictly_sha_pinned() -> None:
    mod = _load_mod(SCRIPT_PATH, "check_github_actions_pins")
    wf_dir = REPO_ROOT / ".github" / "workflows"
    wf_files = sorted(wf_dir.glob("*.yml"))
    assert len(wf_files) >= 6, f"Expected >= 6 workflows, got {[p.name for p in wf_files]}"
    assert mod.main([str(p) for p in wf_files]) == 0


def test_all_src_modules_carry_apache2_header() -> None:
    """Mirror `security.yml` `license-audit` Apache-2.0 header check."""
    missing = []
    for p in sorted((REPO_ROOT / "src" / "zipsr_mlx").rglob("*.py")):
        head = p.read_text(encoding="utf-8")[:600]
        if "Apache License, Version 2.0" not in head:
            missing.append(str(p.relative_to(REPO_ROOT)))
    assert missing == [], f"Missing Apache-2.0 header: {missing}"


def test_release_workflow_isolates_pypi_and_attaches_macos_arm64_only_to_gh_releases() -> None:
    """Lock PyPI to pure py3-none-any and restrict macOS arm64 wheels to GitHub Releases."""
    wf_text = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "\n  publish-pypi:\n" in wf_text
    assert "\n  build-macos-arm64-wheels:\n" in wf_text
    assert "\n  attach-macos-arm64-github-release:\n" in wf_text

    pypi_block = wf_text.split("\n  publish-pypi:\n", 1)[1].split("\n  verify-metal-patha:\n", 1)[0]
    assert "py3-none-any" in pypi_block
    assert "build-macos-arm64-wheels" not in pypi_block
    assert "macos-arm64-wheel" not in pypi_block
    assert "macosx_15_0_arm64" not in pypi_block

    verify_patha = wf_text.split("\n  verify-metal-patha:\n", 1)[1].split(
        "\n  build-macos-arm64-wheels:\n", 1
    )[0]
    assert "inputs.macos_wheels_only == false" in verify_patha

    mac_build = wf_text.split("\n  build-macos-arm64-wheels:\n", 1)[1].split(
        "\n  attach-macos-arm64-github-release:\n", 1
    )[0]
    assert "runs-on: macos-15" in mac_build
    assert "matrix:" not in mac_build
    assert "for PY_VER in 3.10 3.11 3.12 3.13; do" in mac_build
    assert "inputs.tag_name" in mac_build
    assert "name: macos-arm64-wheels-all" in mac_build
    assert 'ZIPSR_ALLOW_RUNTIME_METAL_COMPILE: "1"' in mac_build
    assert "macosx_15_0_arm64" in mac_build
    assert "gh-action-pypi-publish" not in mac_build

    mac_attach = wf_text.split("\n  attach-macos-arm64-github-release:\n", 1)[1]
    assert "name: macos-arm64-wheels-all" in mac_attach
    assert "actions/attest@" in mac_attach
    assert "gh release upload" in mac_attach
    assert "gh-action-pypi-publish" not in mac_attach


def test_cmake_patha_and_release_macos_matrix_contracts() -> None:
    """Lock CMake METAL_LIB generator-expr fix and release.yml macos_wheels_only matrix."""
    cmake_text = (
        REPO_ROOT / "src" / "zipsr_mlx" / "kernels" / "cpp_primitive" / "CMakeLists.txt"
    ).read_text(encoding="utf-8")
    metal_lib_lines = [
        ln for ln in cmake_text.splitlines() if ln.strip().startswith("set(METAL_LIB")
    ]
    assert len(metal_lib_lines) == 1, metal_lib_lines
    assert "$<TARGET_FILE_DIR:" not in metal_lib_lines[0]
    assert "option(ZIPSR_FORCE_RUNTIME_METAL_COMPILE" in cmake_text

    wf_text = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert 'ZIPSR_FORCE_RUNTIME_METAL_COMPILE: "1"' in wf_text
    assert "macos_wheels_only" in wf_text
    assert 'MLX_MINORS="0.31 0.32"' in wf_text
    assert 'MLX_MINORS="0.31 0.32 0.33"' in wf_text
    assert 'mlx-minor: "0.30"' not in wf_text
    assert "MLX_SPEC=" in wf_text and '"${MLX_SPEC}"' in wf_text
    assert "try_load_cpp_extension(strict=True)" in wf_text
    assert 'test "${#WHLS[@]}" -eq 11' in wf_text
    assert (
        "py3-none-any"
        in wf_text.split("\n  publish-pypi:\n", 1)[1].split("\n  verify-metal-patha:\n", 1)[0]
    )
