# Copyright 2026 A2O Labs (Apache-2.0).
"""Contract test enforcing A2O Labs Linux engineering standard (`a2o-checkpatch --strict`)."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from typing import Any

from conftest import REPO_ROOT


def _load_checkpatch() -> Any:
    script = REPO_ROOT / "scripts" / "a2o_checkpatch.py"
    spec = importlib.util.spec_from_file_location("a2o_checkpatch_unit", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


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


def test_fossil_regex_and_orphan_pyc_detection(tmp_path: Path) -> None:
    """Verify fossil fn/file regexes catch wave/redteam and orphan .pyc fails A2O-E05."""
    import datetime as dt

    mod = _load_checkpatch()
    for bad_fn in ("test_wave2_foo", "test_moe_wave_bar", "test_redteam_baz", "test_v013_old"):
        assert mod._FOSSIL_TEST_FN_RE.search(bad_fn), bad_fn
    for ok_fn in ("test_muon_moe3d_streaming", "test_waveform_parity", "test_syrk_symmetry"):
        assert not mod._FOSSIL_TEST_FN_RE.search(ok_fn), ok_fn

    (tmp_path / "src" / "demo" / "core").mkdir(parents=True)
    (tmp_path / "src" / "demo" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "src" / "demo" / "core" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "tests" / "__pycache__").mkdir(parents=True)
    (tmp_path / "tests" / "test_clean.py").write_text(
        "def test_ok() -> None:\n    pass\n", encoding="utf-8"
    )
    (tmp_path / "tests" / "__pycache__" / "test_clean.cpython-312.pyc").write_bytes(b"")
    (tmp_path / "tests" / "__pycache__" / "test_orphan.cpython-312.pyc").write_bytes(b"")
    (tmp_path / "tests" / "test_moe_wave2.py").write_text(
        "def test_ok() -> None:\n    pass\n", encoding="utf-8"
    )
    (tmp_path / "tests" / "test_syrk_redteam.py").write_text(
        "def test_ok() -> None:\n    pass\n", encoding="utf-8"
    )
    (tmp_path / "tests" / "test_fn_bad.py").write_text(
        "def test_wave2_foo() -> None:\n    pass\ndef test_redteam_bar() -> None:\n    pass\n",
        encoding="utf-8",
    )
    cfg_path = tmp_path / ".a2o-checkpatch.toml"
    cfg_path.write_text(
        'package_root = "src/demo"\ntests_root = "tests"\n[layers]\nlayer0_dirs = ["core"]\n',
        encoding="utf-8",
    )
    cfg = mod.load_config(cfg_path, tmp_path)
    syms = {f.symbol for f in mod.run_checks(cfg, dt.date(2026, 12, 28)) if f.rule == "A2O-E05"}
    assert "orphan_pyc:test_orphan.cpython-312.pyc" in syms
    assert "orphan_pyc:test_clean.cpython-312.pyc" not in syms
    assert "test_moe_wave2.py" in syms
    assert "test_syrk_redteam.py" in syms
    assert "fossil_fn:test_wave2_foo" in syms
    assert "fossil_fn:test_redteam_bar" in syms
