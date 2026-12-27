# Copyright 2026 A2O Labs (Apache-2.0).
"""Contract gate verifying a2o-checkpatch detects every rule A2O-E01..E09 and AM-1..AM-5."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CHECKPATCH = _REPO_ROOT / "scripts" / "a2o_checkpatch.py"


def _run_plant_fault() -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", str(_CHECKPATCH), "--plant-fault"],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def test_checkpatch_plant_fault_detects_all_rules_and_antimock() -> None:
    """Assert 9/9 rules and AM-1..AM-5 are caught by a2o_checkpatch.py --plant-fault."""
    proc = _run_plant_fault()
    assert proc.returncode == 1, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "PLANT_FAULT_DETECTED=9/9" in proc.stdout
    for rule in (f"A2O-E0{i}" for i in range(1, 10)):
        assert rule in proc.stdout, f"Missing rule {rule} in {proc.stdout}"
    for tag in ("AM-1", "AM-2", "AM-3", "AM-4", "AM-5"):
        assert tag in proc.stdout, f"Missing anti-mock rule {tag} in {proc.stdout}"


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--plant-fault" in args:
        proc = _run_plant_fault()
        sys.stdout.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        ok = (
            proc.returncode == 1
            and "PLANT_FAULT_DETECTED=9/9" in proc.stdout
            and all(f"AM-{i}" in proc.stdout for i in range(1, 6))
        )
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
