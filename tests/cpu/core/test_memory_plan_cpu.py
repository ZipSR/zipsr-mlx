# Copyright 2026 A2O Labs (Apache-2.0).
"""Pure-CPU tests for Layer-0 plan_memory(), 16 KiB alignment, and CLI --plan-memory."""

from __future__ import annotations

import json
import subprocess
import sys

from conftest import SRC_ROOT
from zipsr_mlx.cli import bench as bench_mod
from zipsr_mlx.core.memory_plan import (
    APPLE_SILICON_PAGE_BYTES,
    MAX_MOE_SCRATCH_BYTES,
    align_16k,
    plan_memory,
)


def test_plan_memory_lazy_import_isolated_zero_mlx() -> None:
    """Verify importing plan_memory and MemoryPlan never imports mlx or torch."""
    probe = (
        "import importlib.abc, sys\n"
        f"sys.path[:0] = [{str(SRC_ROOT.parent)!r}]\n"
        "BLOCKED = {'mlx', 'mlx_lm', 'torch', 'triton'}\n"
        "class Blocker(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname.split('.')[0] in BLOCKED:\n"
        "            raise ImportError(f'blocked: {fullname}')\n"
        "        return None\n"
        "sys.meta_path[:0] = [Blocker()]\n"
        "from zipsr_mlx import MemoryPlan, plan_memory\n"
        "p = plan_memory([('l0.q', (1024, 1024))])\n"
        "assert isinstance(p, MemoryPlan) and p.persistent_bytes_exact > 0\n"
        "print('PLAN_MEM_ISOLATED_OK', p.persistent_bytes_exact)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-c", probe], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "PLAN_MEM_ISOLATED_OK" in proc.stdout


def test_plan_memory_exact_buckets_alignment_and_regimes() -> None:
    """Check 16 KiB alignment, 3.0625 B/p AdamW, FP32 islands, lazy MoE, and P1a/P1b choice."""
    assert align_16k(0) == 0
    assert align_16k(1) == APPLE_SILICON_PAGE_BYTES
    assert align_16k(APPLE_SILICON_PAGE_BYTES) == APPLE_SILICON_PAGE_BYTES

    trunk_n = 1024 * 1024
    p_adam = plan_memory([("layers.0.mlp.up_proj", (1024, 1024))])
    bpp = p_adam.persistent_bytes_exact / float(trunk_n)
    assert abs(bpp - 3.0625) < 0.05
    assert p_adam.persistent_bytes_exact % APPLE_SILICON_PAGE_BYTES == 0

    p_island = plan_memory([("model.norm.weight", (4096,))])
    assert p_island.bucket_params == {"fp32_island": 4096}
    assert p_island.optimizer_state_bytes_exact == align_16k(4096 * 4) * 3

    p_emb = plan_memory(
        [("embed_tokens.weight", (65536, 1024))], emb_state_mode="lazy_row_v_int8_m"
    )
    p_emb_dense = plan_memory(
        [("embed_tokens.weight", (65536, 1024))], emb_state_mode="row_v_int8_m"
    )
    assert p_emb.bucket_params == {"emb_rowv": 65536 * 1024}
    assert p_emb.optimizer_state_bytes_exact == p_emb_dense.optimizer_state_bytes_exact + align_16k(
        65536 * 4
    )

    moe_shapes = [("l0.switch_mlp.gate_proj", (64, 1024, 512))]
    p_moe = plan_memory(moe_shapes, optimizer="muon", lazy_experts=True)
    p_moe_e = plan_memory(moe_shapes, optimizer="muon", lazy_experts=False)
    assert p_moe.moe_scratch_bytes <= MAX_MOE_SCRATCH_BYTES
    assert p_moe.optimizer_state_bytes_exact == p_moe_e.optimizer_state_bytes_exact + align_16k(
        64 * 4
    )

    big_shapes = [(f"l{i}.w", (2048, 2048)) for i in range(8)]
    p_big = plan_memory(
        big_shapes, trainer_mode="p1a", seq_len=512, hidden_size=2048, num_layers=8,
        budget_bytes=1024 * 1024,
    )  # fmt: skip
    assert p_big.recommended_regime == "exceeds_budget" and p_big.fits_budget is False
    assert p_big.headroom_bytes is not None and p_big.headroom_bytes < 0

    mid_base = plan_memory(
        big_shapes, trainer_mode="p1a", seq_len=512, hidden_size=2048, num_layers=8
    )
    assert mid_base.p1b_peak_bytes_estimated < mid_base.p1a_peak_bytes_estimated
    mid_budget = mid_base.p1b_peak_bytes_estimated + 1024
    p_mid = plan_memory(
        big_shapes, trainer_mode="p1a", seq_len=512, hidden_size=2048, num_layers=8,
        budget_bytes=mid_budget,
    )  # fmt: skip
    assert p_mid.recommended_regime == "p1b" and p_mid.fits_budget is False


def test_bench_cli_plan_memory_json(capsys: object) -> None:
    """Verify zipsr-mlx-bench --plan-memory emits valid JSON across all 4 calibration scales."""
    rc = bench_mod.main(
        ["--plan-memory", "--scales", "500m,1.5b,1.5b-emb,moe-switch", "--budget-gb", "16"]
    )
    assert rc == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    data = json.loads(captured.out)
    scales = [row["scale"] for row in data["memory_plans"]]
    assert scales == ["500m", "1.5b", "1.5b-emb", "moe-switch"]
    for row in data["memory_plans"]:
        assert row["persistent_bytes_exact"] > 0
        assert row["peak_bytes_estimated"] >= row["persistent_bytes_exact"]
        assert row["fits_budget"] is True
