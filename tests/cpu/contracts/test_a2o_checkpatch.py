# Copyright 2026 A2O Labs (Apache-2.0).
"""Contract test enforcing A2O Labs Linux engineering standard (`a2o-checkpatch --strict`)."""

from __future__ import annotations

import subprocess
import sys

from conftest import REPO_ROOT


def test_a2o_checkpatch_strict_zero_findings() -> None:
    """Verify zero ERROR and zero WARN findings across the entire repository."""
    script = REPO_ROOT / "scripts" / "a2o_checkpatch.py"
    proc = subprocess.run(
        [sys.executable, "-B", str(script), "--strict"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"a2o-checkpatch failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    )
