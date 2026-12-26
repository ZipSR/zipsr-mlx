# Copyright 2026 A2O Labs (Apache-2.0).
"""Contract tests for frozen PUBLIC_ABI and zero eager optional imports."""

from __future__ import annotations

import json
import subprocess
import sys

from conftest import REPO_ROOT, SRC_ROOT


def test_public_abi_and_lazy_import_isolated() -> None:
    """Verify `import zipsr_mlx` never eagerly imports mlx, mlx_lm, or torch."""
    abi = json.loads((REPO_ROOT / "docs" / "PUBLIC_ABI.json").read_text(encoding="utf-8"))
    expected_all = sorted(abi["top_level_all"])
    probe = (
        "import importlib.abc, json, sys\n"
        f"sys.path[:0] = [{str(SRC_ROOT.parent)!r}]\n"
        "BLOCKED = {'mlx', 'mlx_lm', 'torch', 'triton'}\n"
        "class Blocker(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname.split('.')[0] in BLOCKED:\n"
        "            raise ImportError(f'blocked: {fullname}')\n"
        "        return None\n"
        "sys.meta_path[:0] = [Blocker()]\n"
        "import zipsr_mlx\n"
        "loaded = sorted(m for m in sys.modules if m == 'zipsr_mlx' or m.startswith('zipsr_mlx.'))\n"
        "assert loaded == ['zipsr_mlx'], loaded\n"
        f"assert sorted(zipsr_mlx.__all__) == {expected_all!r}, zipsr_mlx.__all__\n"
        "assert not [m for m in sys.modules if m.split('.')[0] in BLOCKED]\n"
        "print('LAZY_ABI_OK', zipsr_mlx.__version__)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "LAZY_ABI_OK" in proc.stdout
