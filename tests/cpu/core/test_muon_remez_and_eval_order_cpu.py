# Copyright 2026 A2O Labs (Apache-2.0).
"""Static and CPU tests for Muon s3/s4 Remez lock, two-phase eval_gpu, and PyInit guard."""

from __future__ import annotations

import re

import numpy as np
import pytest

from conftest import SRC_ROOT
from zipsr_mlx.core.constants import (
    POLAR_EXPRESS_COEFFS_BY_STEPS,
    resolve_polar_express_coeffs,
)
from zipsr_mlx.optim._muon_moe3d import (
    _resolve_chunk_args,
    _resolve_moe_chunk_size,
    is_muon_3d_moe_param,
)
from zipsr_mlx.optim.muon import ZipSRMuonConfig

CPP_DIR = SRC_ROOT / "kernels" / "cpp_primitive"


def test_resolve_polar_express_coeffs_forbids_truncation() -> None:
    """Ensure 5-step Remez tables are never sliced and only validated s4 is allowed."""
    assert len(resolve_polar_express_coeffs("nanochat_prebaked_1p02", 5)) == 5
    assert ("smooth_knee_8bit_1p02", 4) in POLAR_EXPRESS_COEFFS_BY_STEPS
    assert len(resolve_polar_express_coeffs("smooth_knee_8bit_1p02", 4)) == 4
    with pytest.raises(ValueError, match="slicing 5-step Remez tables is forbidden"):
        resolve_polar_express_coeffs("smooth_knee_8bit_1p02", 3)
    with pytest.raises(ValueError, match="slicing 5-step Remez tables is forbidden"):
        resolve_polar_express_coeffs("nanochat_prebaked_1p02", 4)
    with pytest.raises(ValueError, match="slicing 5-step Remez tables is forbidden"):
        ZipSRMuonConfig(polar_express_variant="smooth_knee_8bit_1p02", ortho_steps=3)
    cfg4 = ZipSRMuonConfig(polar_express_variant="smooth_knee_8bit_1p02", ortho_steps=4)
    assert cfg4.ortho_steps == 4


def test_moe3d_routing_excludes_routers_and_conv3d() -> None:
    """Allow 3D SwitchLinear expert tensors while keeping routers/gates/conv3d excluded."""
    assert is_muon_3d_moe_param(["model.layers.0.mlp.experts.down_proj"], (32, 512, 1024))
    assert not is_muon_3d_moe_param(["model.layers.0.mlp.gate.weight"], (32, 512, 1024))
    assert not is_muon_3d_moe_param(["model.layers.0.mlp.router.weight"], (32, 512, 1024))
    assert not is_muon_3d_moe_param(["model.conv3d.weight"], (8, 16, 3))
    assert not is_muon_3d_moe_param(["lm_head.weight"], (16, 64, 64))


def test_all_eight_cpp_primitives_two_phase_and_no_output_add_temporary() -> None:
    """Static order scan: all 8 eval_gpu donate before set_input_array, zero add_temporary(outputs)."""
    expected_prims = {
        "ZipSRInplaceStepPrimitive",
        "ZipSRBatchInplaceStepPrimitive",
        "ZipSREmbRowvDensePrimitive",
        "ZipSREmbRowvLazyPrimitive",
        "ZipSRMuonInt8Primitive",
        "ZipSRMuonWritebackPrimitive",
        "ZipSRMuonIndexedWritebackPrimitive",
        "ZipSRBf16SyrkPrimitive",
    }
    found: set[str] = set()
    for cpp in sorted(CPP_DIR.glob("*.cpp")):
        text = cpp.read_text(encoding="utf-8")
        assert not re.search(r"enc\.add_temporary\(\s*outputs\[", text), (
            f"Forbidden enc.add_temporary(outputs[...]) in {cpp.name}"
        )
        for m in re.finditer(r"void\s+(\w+)::eval_gpu\s*\([^)]*\)\s*\{", text):
            cls_name = m.group(1)
            if cls_name not in expected_prims:
                continue
            found.add(cls_name)
            body = text[m.end() :].split("\n}\n", maxsplit=1)[0]
            first_bind = body.find("enc.set_input_array")
            for alloc_tok in (
                "donate_or_allocate_output(",
                "prepare_adamw_leaf_buffers(",
                "donate_all_or_allocate(",
                "donate_lazy_all_or_allocate(",
                "copy_shared_buffer(",
                "outputs[",
            ):
                if alloc_tok == "outputs[":
                    for om in re.finditer(r"outputs\[[^\]]+\]\.set_data\(", body):
                        assert first_bind == -1 or om.start() < first_bind, cls_name
                else:
                    pos = body.rfind(alloc_tok)
                    if pos >= 0:
                        assert first_bind == -1 or pos < first_bind, (
                            f"{cls_name}: {alloc_tok} appears after enc.set_input_array"
                        )
    assert found == expected_prims


def test_pyinit_abi_guard_runs_first_in_nb_module() -> None:
    """Ensure verify_runtime_mlx_version_exact() is the very first statement in NB_MODULE."""
    bindings = (CPP_DIR / "bindings.cpp").read_text(encoding="utf-8")
    mod_body = bindings.split("NB_MODULE(zipsr_mlx_ext, m) {", maxsplit=1)[1]
    first_stmt = next(ln.strip() for ln in mod_body.splitlines() if ln.strip())
    assert first_stmt == "verify_runtime_mlx_version_exact();"
    assert "PyExc_ImportError" in bindings
    assert "ZIPSR_COMPILED_MLX_VERSION" in bindings


def test_no_5step_slice_in_muon_py() -> None:
    """Ensure muon.py does not slice POLAR_EXPRESS_COEFFS directly."""
    muon_src = (SRC_ROOT / "optim" / "muon.py").read_text(encoding="utf-8")
    assert "POLAR_EXPRESS_COEFFS[variant][:steps]" not in muon_src
    _ = np.float32(0.0)


def test_muon_moe3d_zero_item_sync() -> None:
    """Ensure 3D SwitchLinear streaming helper contains zero Python .item() calls."""
    moe_src = (SRC_ROOT / "optim" / "_muon_moe3d.py").read_text(encoding="utf-8")
    code_lines = [ln for ln in moe_src.splitlines() if not ln.lstrip().startswith("#")]
    assert ".item(" not in "\n".join(code_lines).replace("zero .item()", "")


def test_resolve_moe_chunk_size_and_arg_validation() -> None:
    """Verify closed-form auto chunking, small-expert floor, overrides, and error guards."""
    assert _resolve_moe_chunk_size((8, 512, 512), "auto") == 1
    assert _resolve_moe_chunk_size((16, 512, 512), "auto") == 4
    assert _resolve_moe_chunk_size((64, 512, 512), "auto") == 16
    assert _resolve_moe_chunk_size((128, 512, 512), "auto") == 16
    assert _resolve_moe_chunk_size((256, 512, 512), "auto") == 16
    assert _resolve_moe_chunk_size((8, 1536, 1536), "auto") == 1
    assert _resolve_moe_chunk_size((8, 512, 512), 4) == 4
    assert _resolve_moe_chunk_size((8, 512, 512), 32) == 8
    assert _resolve_chunk_args("auto", 4) == 4
    assert _resolve_chunk_args(4, 4) == 4
    for bad in (0, -2, True, "bad"):
        with pytest.raises(ValueError):
            _resolve_moe_chunk_size((8, 512, 512), bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Conflicting"):
        _resolve_chunk_args(4, 8)
