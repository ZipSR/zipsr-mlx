# Copyright 2026 A2O Labs (Apache-2.0).
"""Live Metal parity & fail-closed tests for opt-in layerwise trainer (BG-W2-P1B-01..05)."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pytest

from zipsr_mlx.kernels.metal_dispatch import metal_kernels_available
from zipsr_mlx.optim.mlx_optimizer import ZipSRAdamWMLX

pytestmark = [
    pytest.mark.metal,
    pytest.mark.skipif(not metal_kernels_available(), reason="Apple Silicon MLX Metal required"),
]


def _build_toy_qwen(mx: Any, *, tie: bool, seed: int = 2026) -> Any:
    from mlx.utils import tree_map
    from mlx_lm.models import qwen2

    mx.random.seed(seed)
    args = qwen2.ModelArgs(
        model_type="qwen2",
        hidden_size=1536,
        num_hidden_layers=4,
        intermediate_size=4096,
        num_attention_heads=12,
        num_key_value_heads=4,
        rms_norm_eps=1e-6,
        vocab_size=32000,
        tie_word_embeddings=tie,
        rope_theta=10000.0,
    )
    model = qwen2.Model(args)
    model.update(
        tree_map(
            lambda x: (
                x.astype(mx.bfloat16)
                if isinstance(x, mx.array) and x.dtype in (mx.float16, mx.float32, mx.bfloat16)
                else x
            ),
            model.parameters(),
        )
    )
    mx.eval(model.parameters())
    return model


def _tree_sha16(mx: Any, tree: Any) -> dict[str, str]:
    from mlx.utils import tree_flatten

    out: dict[str, str] = {}
    for k, v in tree_flatten(tree):
        if isinstance(v, mx.array):
            raw = (
                np.array(v.view(mx.uint16), dtype=np.uint16).tobytes()
                if v.dtype == mx.bfloat16
                else np.array(v).tobytes()
            )
            out[k] = f"{v.dtype}:{tuple(v.shape)}:{hashlib.sha256(raw).hexdigest()[:16]}"
    return dict(sorted(out.items()))


def test_layerwise_optin_fail_closed_guards() -> None:
    """Reject missing opt-in flag, global max_grad_norm, and grad_accum > 1 with ValueError."""
    import mlx.core as mx

    model = _build_toy_qwen(mx, tie=True)
    opt = ZipSRAdamWMLX(learning_rate=2e-5, emb_state_mode="row_v_int8_m")
    with pytest.raises(ValueError, match="experimental_p1b"):
        opt.make_layerwise_compiled_trainer(model)
    with pytest.raises(ValueError, match="max_grad_norm"):
        opt.make_layerwise_compiled_trainer(model, experimental_p1b=True, max_grad_norm=1.0)
    with pytest.raises(ValueError, match="grad_accum"):
        opt.make_layerwise_compiled_trainer(model, experimental_p1b=True, grad_accum=2)


@pytest.mark.parametrize("tie", [True, False])
def test_layerwise_exact_ce_twenty_step_zero_bit_parity_and_donation(tie: bool) -> None:
    """Assert 20-step 0-bit SHA-256 parity vs eager and 100% ctypes.addressof donation."""
    import mlx.core as mx
    import mlx.nn as nn

    seq = 64
    steps = 20
    ids = [100 + ((i * 7 + 13) % 2000) for i in range(seq + steps * 4 + 16)]
    batches = [
        mx.array(ids[s * 2 : s * 2 + seq + 1], dtype=mx.int32).reshape(1, -1) for s in range(steps)
    ]
    mx.eval(*batches)

    # Eager reference run.
    m_ref = _build_toy_qwen(mx, tie=tie)
    o_ref = ZipSRAdamWMLX(
        learning_rate=2e-5, weight_decay=0.01, seed=42, emb_state_mode="row_v_int8_m"
    )

    def _ce_loss(m: Any, b: Any) -> Any:
        return mx.mean(nn.losses.cross_entropy(m(b[:, :-1]).astype(mx.float32), b[:, 1:]))

    vag = nn.value_and_grad(m_ref, _ce_loss)
    for b in batches:
        loss_r, grads_r = vag(m_ref, b)
        mx.eval(loss_r, grads_r)
        o_ref.update(m_ref, grads_r)
        mx.eval(m_ref.parameters(), o_ref.state)
        del grads_r, loss_r
    ref_p = _tree_sha16(mx, m_ref.trainable_parameters())
    ref_s = _tree_sha16(mx, o_ref.state)
    del m_ref, o_ref

    # Opt-in layerwise run with donation pointer verification.
    m_lw = _build_toy_qwen(mx, tie=tie)
    o_lw = ZipSRAdamWMLX(
        learning_rate=2e-5, weight_decay=0.01, seed=42, emb_state_mode="row_v_int8_m"
    )
    trainer = o_lw.make_layerwise_compiled_trainer(
        m_lw, experimental_p1b=True, tie=tie, use_chunked_ce=False, verify_donation=True
    )
    for b in batches:
        _loss, info = trainer(b)
        assert info["donation_rate"] == 1.0, f"donation drop tie={tie}: {info}"
    got_p = _tree_sha16(mx, m_lw.trainable_parameters())
    got_s = _tree_sha16(mx, o_lw.state)
    assert got_p == ref_p, f"param SHA mismatch tie={tie}"
    assert got_s == ref_s, f"state SHA mismatch tie={tie}"


def test_layerwise_chunked_ce_smoke_and_donation() -> None:
    """Assert chunked CE (pre-eval arange scatter) stays <= 5.2e-3 vs exact CE and donates 100%."""
    import mlx.core as mx
    import mlx.nn as nn

    batch = mx.array([100 + ((i * 11 + 5) % 2000) for i in range(65)], dtype=mx.int32).reshape(
        1, -1
    )
    mx.eval(batch)
    m_ex = _build_toy_qwen(mx, tie=True)
    exact_loss = float(
        mx.mean(
            nn.losses.cross_entropy(m_ex(batch[:, :-1]).astype(mx.float32), batch[:, 1:])
        ).item()
    )
    o_ch = ZipSRAdamWMLX(
        learning_rate=2e-5, weight_decay=0.01, seed=42, emb_state_mode="row_v_int8_m"
    )
    trainer = o_ch.make_layerwise_compiled_trainer(
        m_ex, experimental_p1b=True, tie=True, use_chunked_ce=True, verify_donation=True
    )
    ch_loss, info = trainer(batch)
    assert np.isfinite(ch_loss)
    assert abs(ch_loss - exact_loss) <= 5.2e-3
    assert info["donation_rate"] == 1.0
