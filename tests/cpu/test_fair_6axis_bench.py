# Copyright 2026 A2O Labs (Apache-2.0).
"""Zero-mock CPU unit tests for Wave 2F 6-axis fair benchmark protocol & P1b guards."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from zipsr_mlx.cli._fair_6axis import (
    HARDWARE_SCOPE,
    classify_model_tier,
    evaluate_convergence_metrics,
    evaluate_fair_validity,
    parse_macos_swapusage,
    validate_model_vocab_unshrunk,
)
from zipsr_mlx.cli.bench import _SCALE_PRESETS, _VALID_EMB_MODES, _preset_shapes
from zipsr_mlx.optim._layerwise_trainer import validate_layerwise_optin_args


def test_axis1_presets_and_unshrunk_vocab_guard(tmp_path: Path) -> None:
    assert "1.5b-emb" in _SCALE_PRESETS
    assert "3b-emb" in _SCALE_PRESETS
    assert "7b-emb" in _SCALE_PRESETS
    assert "lazy_row_v_int8_m" in _VALID_EMB_MODES
    emb_3b = dict(_preset_shapes("3b-emb"))["embed_tokens.weight"]
    emb_7b = dict(_preset_shapes("7b-emb"))["embed_tokens.weight"]
    assert emb_3b[0] == 151936
    assert emb_7b[0] == 152064
    assert classify_model_tier(500_000_000) == "Tier-S"
    assert classify_model_tier(3_085_000_000) == "Tier-M"
    assert classify_model_tier(7_615_000_000) == "Tier-L"
    assert classify_model_tier(32_000_000_000) == "Tier-XL"

    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps({"vocab_size": 151936}), encoding="utf-8")
    assert validate_model_vocab_unshrunk(cfg_file, 151936) == (151936, False)
    with pytest.raises(ValueError, match="Shrunk or mismatched"):
        validate_model_vocab_unshrunk(cfg_file, 32000)


def test_axis3_swap_parser_and_fair_validity_gate() -> None:
    raw_zero = "total = 1024.00M  used = 0.00M  free = 1024.00M  (encrypted)"
    raw_mb = "total = 2048.00M  used = 12.50M  free = 2035.50M  (encrypted)"
    raw_gb = "total = 4.00G  used = 0.25G  free = 3.75G  (encrypted)"
    assert parse_macos_swapusage(raw_zero) == 0.0
    assert parse_macos_swapusage(raw_mb) == 12.5
    assert parse_macos_swapusage(raw_gb) == 256.0

    ok = evaluate_fair_validity(0.0, 0.0, wired_limit_modified=False)
    assert ok["swap_zero_pass"] is True and ok["fair_valid"] is True
    bad_swap = evaluate_fair_validity(10.0, 10.5, wired_limit_modified=False)
    assert bad_swap["swap_delta_mb"] == 0.5 and bad_swap["fair_valid"] is False
    bad_wired = evaluate_fair_validity(0.0, 0.0, wired_limit_modified=True)
    assert bad_wired["fair_valid"] is False


def test_axis4_axis5_convergence_and_ttq() -> None:
    curve = [
        {"step": 5, "wall_s": 2.5, "val_loss": 2.4},
        {"step": 10, "wall_s": 5.0, "val_loss": 1.8},
        {"step": 15, "wall_s": 7.5, "val_loss": 1.5},
        {"step": 20, "wall_s": 10.0, "val_loss": 1.4},
    ]
    smoke = evaluate_convergence_metrics(
        curve, baseline_final_val_loss=1.395, target_val_loss=1.6, steps=20, seeds=2
    )
    assert smoke["convergence_scope"] == "smoke_validation_curve"
    assert smoke["final_delta_val_loss_nats"] == 0.005
    assert smoke["delta_val_loss_pass"] is True
    assert smoke["tail_quarter_slope_non_divergent"] is True
    assert smoke["ttq_wall_s"] == 7.5

    long_run = evaluate_convergence_metrics(
        curve, baseline_final_val_loss=1.38, target_val_loss=0.5, steps=2000, seeds=2
    )
    assert long_run["convergence_scope"] == "long_horizon_eligible"
    assert long_run["delta_val_loss_pass"] is False
    assert long_run["ttq_wall_s"] is None


def test_axis6_scope_and_layerwise_fail_closed_guards() -> None:
    assert HARDWARE_SCOPE == "universal_apple_silicon_m1_to_m6"
    with pytest.raises(ValueError, match="experimental_p1b"):
        validate_layerwise_optin_args(experimental_p1b=False, max_grad_norm=None, grad_accum=1)
    with pytest.raises(ValueError, match="max_grad_norm"):
        validate_layerwise_optin_args(experimental_p1b=True, max_grad_norm=1.0, grad_accum=1)
    with pytest.raises(ValueError, match="grad_accum"):
        validate_layerwise_optin_args(experimental_p1b=True, max_grad_norm=None, grad_accum=4)
    validate_layerwise_optin_args(experimental_p1b=True, max_grad_norm=None, grad_accum=1)


def test_sysctl_bin_fallback_resolves_string() -> None:
    from zipsr_mlx.cli._fair_6axis import _sysctl_bin

    assert _sysctl_bin() in ("sysctl", "/usr/sbin/sysctl") or _sysctl_bin().endswith("/sysctl")
