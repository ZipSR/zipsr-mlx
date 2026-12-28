# Copyright 2026 A2O Labs (Apache-2.0).
"""CPU oracle, AST zero-sync, and Schema v1 tests for 3D MoE O(1) lazy decay."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from conftest import SRC_ROOT
from zipsr_mlx.core.muon_lazy_oracle import (
    MoeLazyDecaySchedule,
    compute_muon_w_sat,
    flush_muon_moe_lazy_expert_cpu_ref,
    step_muon_moe_lazy_expert_cpu_ref,
)
from zipsr_mlx.optim.muon import ZipSRMuon


def test_muon_lazy_schedule_cosine_d_wd_and_w_sat() -> None:
    """Verify FP64 prefix log-WD under warmup+cosine LR matches explicit product <= 1e-6."""
    assert compute_muon_w_sat(0.95) == 405
    assert compute_muon_w_sat(0.0) == 1
    sched = MoeLazyDecaySchedule(momentum=0.95, weight_decay=0.1)
    lrs: list[float] = []
    total_steps = 500
    for step in range(1, total_steps + 1):
        if step <= 20:
            lr = 3e-4 * (step / 20.0)
        else:
            prog = (step - 20) / float(total_steps - 20)
            lr = 3e-5 + 0.5 * (3e-4 - 3e-5) * (1.0 + math.cos(math.pi * prog))
        lrs.append(lr)
        sched.advance_step(lr)

    for s, t in ((0, 120), (15, 250), (200, 480)):
        exact = 1.0
        for j in range(s, t):
            exact *= 1.0 - lrs[j] * 0.1
        got = sched.d_wd_factor(s, t)
        assert abs(got - exact) / exact <= 1e-6

    d_tbl, b_tbl = sched.build_step_tables_np(total_steps)
    assert math.isclose(float(d_tbl[total_steps]), 1.0, rel_tol=0.0, abs_tol=1e-7)
    assert float(b_tbl[0]) == 0.0 and float(b_tbl[total_steps]) == 0.0
    assert float(b_tbl[total_steps - 405]) == 0.0
    assert float(b_tbl[total_steps - 10]) > 0.0

    _, bf_tbl = sched.build_flush_tables_np(total_steps)
    assert float(bf_tbl[0]) == -1.0 and float(bf_tbl[total_steps]) == -1.0

    with pytest.raises(ValueError, match="log1p"):
        bad = MoeLazyDecaySchedule(momentum=0.95, weight_decay=1.0)
        bad.advance_step(1.0)


def test_muon_lazy_nesterov_identity_and_cwd_sign_preservation() -> None:
    """Verify beta**dt Nesterov identity across dt={1,7,50,500} and strict CWD sign."""
    rng = np.random.default_rng(7)
    p0 = rng.standard_normal((8, 16)).astype(np.float32) * 0.25
    p_u16 = (p0.view(np.uint32) >> np.uint32(16)).astype(np.uint16)
    m_s = rng.standard_normal((8, 16)).astype(np.float32) * 0.1
    g_t = rng.standard_normal((8, 16)).astype(np.float32) * 0.05
    o_t = rng.standard_normal((8, 16)).astype(np.float32) * 0.05

    for beta in (0.0, 0.95):
        sched = MoeLazyDecaySchedule(momentum=beta, weight_decay=0.05)
        for _ in range(520):
            sched.advance_step(0.02)
        for dt in (1, 7, 50, 500):
            s = 10
            t = s + dt
            _, m_new, upd = step_muon_moe_lazy_expert_cpu_ref(
                p_u16, m_s, g_t, o_t, last_step=s, cur_step=t,
                schedule=sched, eff_lr=0.02, expert_id=0, use_cwd=True,
            )  # fmt: skip
            b_pow = 0.0 if (beta == 0.0 or dt >= 405) else (beta**dt)
            m_exp = b_pow * m_s + (1.0 - beta) * g_t
            upd_exp = (1.0 - beta) * g_t + beta * m_exp
            assert np.allclose(m_new, m_exp, rtol=1e-5, atol=1e-6)
            assert np.allclose(upd, upd_exp, rtol=1e-5, atol=1e-6)

    p_f, m_f = flush_muon_moe_lazy_expert_cpu_ref(
        p_u16, m_s, last_step=520, target_step=520, schedule=sched, expert_id=0
    )
    assert np.array_equal(p_f, p_u16) and np.array_equal(m_f, m_s)


def test_muon_moe_lazy_zero_item_sync_ast() -> None:
    """Forbid any .item() call inside _muon_moe3d.py and _muon_moe_lazy.py."""
    for rel in ("optim/_muon_moe3d.py", "optim/_muon_moe_lazy.py"):
        src_path = Path(SRC_ROOT) / rel
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        item_calls = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "item"
        ]
        assert item_calls == [], f"Forbidden .item() call(s) in {rel}: {item_calls}"


def test_muon_lazy_weakref_fail_closed_and_ckpt_roundtrip(mlx_cpu_backend: object) -> None:
    """Verify auto-flush on state_dict(), dead weakref RuntimeError, and 3D Schema restore."""
    mx = mlx_cpu_backend.mx  # type: ignore[attr-defined]

    class _MoeHolder:
        def __init__(self, w3d: object) -> None:
            self.params = {"switch_w1": w3d}

        def trainable_parameters(self) -> dict[str, object]:
            return dict(self.params)

        def update(self, upd: dict[str, object]) -> None:
            self.params.update(upd)

    w0 = mx.array(np.full((4, 8, 128), 0.5, dtype=np.float32), dtype=mx.float32)
    g0 = mx.array(np.ones((4, 8, 128), dtype=np.float32) * 0.05, dtype=mx.float32)
    counts = mx.array(np.array([2, 0, 1, 0], dtype=np.int32), dtype=mx.int32)
    model = _MoeHolder(w0)
    opt = ZipSRMuon(learning_rate=0.02, weight_decay=0.05, use_cpp_extension=False)
    opt.step_model(model, {"switch_w1": g0}, expert_counts=counts, lazy_experts=True)
    opt.step_model(model, {"switch_w1": g0}, expert_counts=counts, lazy_experts=True)
    assert opt._moe_lazy_dirty["switch_w1"] is True
    assert np.allclose(np.array(model.params["switch_w1"])[1], 0.5, rtol=0.0, atol=0.0)

    opt._bound_model_ref = None
    with pytest.raises(RuntimeError, match="flush_lazy_experts"):
        opt.state_dict()

    assert opt.flush_lazy_experts(model) == 1
    assert opt.flush_lazy_experts(model) == 0
    expected_sleep = 0.5 * ((1.0 - 0.02 * 0.05) ** 2)
    assert np.allclose(np.array(model.params["switch_w1"])[1], expected_sleep, rtol=0.0, atol=1e-4)
    sd = opt.state_dict()
    assert sd["meta"]["schema_version"] == 1
    assert sd["meta"]["moe3d_shapes"]["switch_w1"] == [4, 8, 128]
    opt2 = ZipSRMuon(learning_rate=0.02, weight_decay=0.05, use_cpp_extension=False)
    opt2.load_state_dict(sd)
    assert opt2.muon_state["switch_w1"][0].shape == (4, 8, 128)
    assert opt2.step_num == 2


def test_muon_lazy_to_eager_step_auto_flushes_dirty_experts(mlx_cpu_backend: object) -> None:
    """Verify switching lazy_experts=True -> False auto-flushes dirty 3D MoE experts."""
    mx = mlx_cpu_backend.mx  # type: ignore[attr-defined]

    class _MoeHolder:
        def __init__(self, w3d: object) -> None:
            self.params = {"switch_w1": w3d}

        def trainable_parameters(self) -> dict[str, object]:
            return dict(self.params)

        def update(self, upd: dict[str, object]) -> None:
            self.params.update(upd)

    w0 = mx.array(np.full((4, 8, 128), 0.5, dtype=np.float32), dtype=mx.float32)
    g0 = mx.array(np.ones((4, 8, 128), dtype=np.float32) * 0.05, dtype=mx.float32)
    counts = mx.array(np.array([2, 0, 1, 0], dtype=np.int32), dtype=mx.int32)
    model = _MoeHolder(w0)
    opt = ZipSRMuon(learning_rate=0.02, weight_decay=0.05, use_cpp_extension=False)
    opt.step_model(model, {"switch_w1": g0}, expert_counts=counts, lazy_experts=True)
    opt.step_model(model, {"switch_w1": g0}, expert_counts=counts, lazy_experts=True)
    assert opt._moe_lazy_dirty["switch_w1"] is True
    assert np.allclose(np.array(model.params["switch_w1"])[1], 0.5, rtol=0.0, atol=0.0)

    opt.step_model(model, {"switch_w1": g0}, expert_counts=counts, lazy_experts=False)
    assert opt._moe_lazy_dirty["switch_w1"] is False
    assert opt.step_num == 3
    expected_sleep = 0.5 * ((1.0 - 0.02 * 0.05) ** 3)
    assert np.allclose(np.array(model.params["switch_w1"])[1], expected_sleep, rtol=0.0, atol=1e-4)
