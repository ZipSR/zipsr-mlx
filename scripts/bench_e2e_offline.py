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
"""Hard-offline 6-axis Apple Silicon E2E verification harness for ZipSR-MLX (Wave 2F)."""

from __future__ import annotations

import argparse
import functools
import gc
import hashlib
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Ensure repo src is importable when running as a standalone script.
_REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))

from zipsr_mlx.cli._fair_6axis import (  # noqa: E402
    HARDWARE_SCOPE,
    classify_model_tier,
    collect_silicon_metadata,
    evaluate_convergence_metrics,
    evaluate_fair_validity,
    process_rss_gib,
    read_macos_swap_used_mb,
    validate_model_vocab_unshrunk,
)

_CACHE_LIMIT_BYTES = 512 * 1024 * 1024
_CACHE_LIMIT_MB = 512
_BASE_LR = 2e-5
_WARMUP_STEPS = 4
_GRAD_CLIP_NORM = 1.0
_WEIGHT_DECAY = 0.01
_BETAS = (0.9, 0.999)
_EPS = 1e-8
_SEED = 42

_PUBLIC_CORPUS = (
    "Stochastic rounding preserves unbiased expectation when updating low-precision neural network "
    "weights without maintaining full-precision master copies. In large transformer pretraining and "
    "post-training, optimizer states and master weights dominate device memory bandwidth and "
    "capacity. By keeping normalization layers and sensitive routing gates in thirty-two-bit "
    "floating point while compressing two-dimensional projection matrices into four-bit "
    "normal-float first moments and dynamic second moments with block-one-twenty-eight scaling, "
    "memory footprint drops sharply with minimal overhead. Unified memory architectures such as "
    "Apple Silicon are especially sensitive to memory traffic per optimizer step because effective "
    "bandwidth is shared between compute units and system tasks. Avoiding copy-on-write buffer "
    "duplication keeps peak memory near the steady-state footprint, enabling full-parameter "
    "fine-tuning of larger language models locally on sixteen-gigabyte workstations. "
    "Deterministic counter-based Philox random number generation ensures reproducible rounding "
    "trajectories across devices and simplifies cross-stack numerical verification."
)

# (model_name, tok_name, seq_len, default_steps, use_gc, trainer_mode, clip_norm, emb_mode)
_ARM_SPECS: dict[str, tuple[str, str, int, int, bool, str, float | None, str]] = {
    "arm_a_stock_adamw_bf16_rtn": (
        "Qwen2.5-1.5B",
        "Qwen2.5-1.5B",
        64,
        20,
        False,
        "single_graph",
        1.0,
        "fp32",
    ),
    "arm_b_zipsr_legacy_metal_py": (
        "Qwen2.5-1.5B",
        "Qwen2.5-1.5B",
        64,
        20,
        False,
        "single_graph",
        1.0,
        "fp32",
    ),
    "arm_c_zipsr_mlx_fp32_emb": (
        "Qwen2.5-1.5B",
        "Qwen2.5-1.5B",
        64,
        20,
        False,
        "single_graph",
        1.0,
        "fp32",
    ),
    "arm_d_zipsr_mlx_rowv_emb": (
        "Qwen2.5-1.5B",
        "Qwen2.5-1.5B",
        64,
        20,
        False,
        "single_graph",
        1.0,
        "row_v_int8_m",
    ),
    "arm_e_zipsr_mlx_rowv_seq512_gc": (
        "Qwen2.5-1.5B",
        "Qwen2.5-1.5B",
        512,
        10,
        True,
        "single_graph",
        1.0,
        "row_v_int8_m",
    ),
    "tinyllama_1p1b_fp32": (
        "TinyLlama-1.1B",
        "TinyLlama-1.1B",
        64,
        10,
        False,
        "single_graph",
        1.0,
        "fp32",
    ),
    "tinyllama_1p1b_rowv": (
        "TinyLlama-1.1B",
        "TinyLlama-1.1B",
        64,
        10,
        False,
        "single_graph",
        1.0,
        "row_v_int8_m",
    ),
    "qwen25_0p5b_fp32": (
        "Qwen2.5-0.5B",
        "Qwen2.5-1.5B",
        64,
        10,
        False,
        "single_graph",
        1.0,
        "fp32",
    ),
    "qwen25_0p5b_rowv": (
        "Qwen2.5-0.5B",
        "Qwen2.5-1.5B",
        64,
        10,
        False,
        "single_graph",
        1.0,
        "row_v_int8_m",
    ),
    # Wave 2F side-by-side unclipped controls & P1a / P1b opt-in arms (BG-W2-P1B-04):
    "single_graph_qwen15b_seq64_noclip": (
        "Qwen2.5-1.5B",
        "Qwen2.5-1.5B",
        64,
        10,
        False,
        "single_graph",
        None,
        "row_v_int8_m",
    ),
    "p1a_qwen15b_seq64_noclip": (
        "Qwen2.5-1.5B",
        "Qwen2.5-1.5B",
        64,
        10,
        False,
        "p1a_two_stage",
        None,
        "row_v_int8_m",
    ),
    "p1a_qwen15b_seq64_clip1": (
        "Qwen2.5-1.5B",
        "Qwen2.5-1.5B",
        64,
        10,
        False,
        "p1a_two_stage",
        1.0,
        "row_v_int8_m",
    ),
    "p1b_qwen15b_seq64_optin": (
        "Qwen2.5-1.5B",
        "Qwen2.5-1.5B",
        64,
        10,
        False,
        "p1b_layerwise_optin",
        None,
        "row_v_int8_m",
    ),
    "p1a_qwen15b_seq512_gc": (
        "Qwen2.5-1.5B",
        "Qwen2.5-1.5B",
        512,
        6,
        True,
        "p1a_two_stage",
        1.0,
        "row_v_int8_m",
    ),
    "p1b_qwen15b_seq512_optin": (
        "Qwen2.5-1.5B",
        "Qwen2.5-1.5B",
        512,
        6,
        False,
        "p1b_layerwise_optin",
        None,
        "row_v_int8_m",
    ),
}
_ALL_ARMS: tuple[str, ...] = (*_ARM_SPECS.keys(), "unique_token_0bit")
_CONTROL_IDS: dict[str, str] = {
    "single_graph_qwen15b_seq64_noclip": "single_graph_qwen15b_seq64_noclip",
    "p1a_qwen15b_seq64_noclip": "single_graph_qwen15b_seq64_noclip",
    "p1a_qwen15b_seq64_clip1": "arm_d_zipsr_mlx_rowv_emb",
    "p1b_qwen15b_seq64_optin": "single_graph_qwen15b_seq64_noclip",
    "p1a_qwen15b_seq512_gc": "arm_e_zipsr_mlx_rowv_seq512_gc",
    "p1b_qwen15b_seq512_optin": "p1a_qwen15b_seq512_gc",
}


def _install_offline_guard() -> None:
    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1":
        raise SystemExit(
            "OFFLINE_VERIFICATION_NO_NETWORK: set HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1"
        )

    def _blocked_connect(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("OFFLINE_VERIFICATION_NO_NETWORK")

    socket.socket.connect = _blocked_connect  # type: ignore[method-assign]
    socket.create_connection = _blocked_connect  # type: ignore[assignment]


def _mem_fn(mx: Any, name: str) -> Any:
    return getattr(mx, name, None) or getattr(getattr(mx, "metal", None), name, None)


def _active_bytes(mx: Any) -> int:
    fn = _mem_fn(mx, "get_active_memory")
    return int(fn()) if callable(fn) else 0


def _peak_bytes(mx: Any) -> int:
    fn = _mem_fn(mx, "get_peak_memory")
    return int(fn()) if callable(fn) else 0


def _reset_peak(mx: Any) -> None:
    fn = _mem_fn(mx, "reset_peak_memory")
    if callable(fn):
        fn()


def _clear_cache(mx: Any) -> None:
    gc.collect()
    fn = _mem_fn(mx, "clear_cache")
    if callable(fn):
        fn()


def _set_cache_limit(mx: Any) -> None:
    fn = _mem_fn(mx, "set_cache_limit")
    if callable(fn):
        fn(_CACHE_LIMIT_BYTES)


def _pure_mx_lr_schedule(mx: Any, base_lr: float, total_steps: int, warmup_steps: int) -> Any:
    """Return an mx.compile-compatible linear-warmup cosine LR schedule decaying to 0.1 * base_lr."""
    min_lr = 0.1 * base_lr
    decay_steps = float(max(1, total_steps - warmup_steps))
    warmup_f = float(max(1, warmup_steps))
    min_a, span_a = mx.array(min_lr, mx.float32), mx.array(base_lr - min_lr, mx.float32)
    pi_a, half_a = mx.array(math.pi, mx.float32), mx.array(0.5, mx.float32)
    one_a, zero_a = mx.array(1.0, mx.float32), mx.array(0.0, mx.float32)

    def _sched(step: Any) -> Any:
        step_a = step.astype(mx.float32) if hasattr(step, "astype") else mx.array(step, mx.float32)
        step1 = step_a + one_a
        wu_lr = min_a + span_a * mx.minimum(one_a, step1 / mx.array(warmup_f, mx.float32))
        prog = mx.minimum(
            one_a, mx.maximum(zero_a, (step1 - mx.array(warmup_f, mx.float32)) / decay_steps)
        )
        cos_lr = min_a + half_a * span_a * (one_a + mx.cos(pi_a * prog))
        if warmup_steps <= 0:
            return cos_lr
        return mx.where(step1 <= mx.array(float(warmup_steps), mx.float32), wu_lr, cos_lr)

    return _sched


def _load_token_ids(tok_dir: Path | None, seq_len: int, n_steps: int) -> list[int]:
    ids: list[int] = []
    if tok_dir is not None and (tok_dir / "tokenizer.json").is_file():
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)  # nosec B615
        ids = [int(x) for x in tok.encode(_PUBLIC_CORPUS)]
        del tok
    if not ids:
        ids = [100 + ((i * 7 + 13) % 2000) for i in range(max(256, seq_len + n_steps * 4))]
    need = seq_len + 1 + n_steps * 4 + 32
    while len(ids) < need:
        ids = ids + ids
    return ids


def _make_batches(mx: Any, ids: list[int], seq_len: int, n_steps: int, seed: int) -> list[Any]:
    mod = max(1, len(ids) - seq_len - 1)
    stride = max(1, mod // max(1, n_steps))
    offset = (seed * 13) % mod
    out = [
        mx.array(
            ids[(offset + s * stride) % mod : ((offset + s * stride) % mod) + seq_len + 1], mx.int32
        ).reshape(1, -1)
        for s in range(n_steps)
    ]
    mx.eval(*out)
    return out


def _cast_model_bfloat16(mx: Any, model: Any) -> None:
    from mlx.utils import tree_map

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


def _loss_fn(mx: Any, nn: Any, model: Any, tok_batch: Any) -> Any:
    logits = model(tok_batch[:, :-1])
    return nn.losses.cross_entropy(logits.astype(mx.float32), tok_batch[:, 1:], reduction="mean")


def _extract_model_vocab(model: Any) -> int | None:
    emb = getattr(getattr(model, "model", None), "embed_tokens", None)
    w = getattr(emb, "weight", None)
    return int(w.shape[0]) if w is not None and len(w.shape) == 2 else None


def _make_compiled_single_graph(
    mx: Any,
    optim: Any,
    model: Any,
    opt: Any,
    loss_and_grad: Any,
    state_list: list[Any],
    clip_norm: float | None,
    trace_box: dict[str, int],
) -> Any:
    @functools.partial(mx.compile, inputs=state_list, outputs=state_list)
    def _step(tok_b: Any) -> Any:
        trace_box["n"] += 1
        loss_v, grads_v = loss_and_grad(model, tok_b)
        if clip_norm is not None:
            grads_v, _ = optim.clip_grad_norm(grads_v, max_norm=clip_norm)
        opt.update(model, grads_v)
        return loss_v

    return _step


def _eval_val_loss(mx: Any, nn: Any, model: Any, val_batch: Any) -> float:
    val = _loss_fn(mx, nn, model, val_batch)
    mx.eval(val)
    return round(float(val.item()), 6)


def _run_model_arm(
    arm: str,
    models_root: Path,
    *,
    max_steps: int | None,
    val_every: int,
    target_val_loss: float | None,
    seed: int,
    n_seeds_total: int,
) -> dict[str, Any]:
    import mlx.core as mx

    _set_cache_limit(mx)
    _clear_cache(mx)
    pre_load_active = _active_bytes(mx)
    assert pre_load_active == 0, f"Expected 0 active bytes before load, got {pre_load_active}"
    swap_before = read_macos_swap_used_mb()
    _reset_peak(mx)

    import mlx.nn as nn
    import mlx.optimizers as optim
    import numpy as np
    from mlx.utils import tree_flatten
    from mlx_lm.tuner.trainer import grad_checkpoint
    from mlx_lm.utils import load_model

    from zipsr_mlx import __version__ as zipsr_ver
    from zipsr_mlx.kernels._ext_loader import probe_ext_capabilities
    from zipsr_mlx.optim.adamw import ZipSRAdamW
    from zipsr_mlx.optim.mlx_optimizer import ZipSRAdamWMLX

    model_name, tok_name, seq_len, def_steps, use_gc, trainer_mode, clip_norm, emb_mode = (
        _ARM_SPECS[arm]
    )
    steps = int(max_steps) if max_steps is not None else def_steps
    ids = _load_token_ids(models_root / tok_name, seq_len, steps + 2)
    batches = _make_batches(mx, ids, seq_len, steps + 1, seed)
    val_batch = batches.pop()
    batch_digest = hashlib.sha256(np.array(batches[0], dtype=np.int32).tobytes()).hexdigest()[:16]

    model_dir = models_root / model_name
    model, _cfg = load_model(model_dir)
    vocab_size, vocab_shrunk = validate_model_vocab_unshrunk(
        model_dir / "config.json", _extract_model_vocab(model)
    )
    _cast_model_bfloat16(mx, model)
    if use_gc:
        grad_checkpoint(model.layers[0])
    _clear_cache(mx)
    _reset_peak(mx)

    n_params = sum(int(p.size) for _, p in tree_flatten(model.trainable_parameters()))
    lr_sched = _pure_mx_lr_schedule(mx, _BASE_LR, steps, min(_WARMUP_STEPS, max(1, steps // 5)))
    loss_and_grad = nn.value_and_grad(model, lambda m, b: _loss_fn(mx, nn, m, b))

    opt_kind = "mlx_ext"
    opt: Any
    if arm == "arm_a_stock_adamw_bf16_rtn":
        opt_kind = "stock"
        opt = optim.AdamW(
            learning_rate=lr_sched, betas=list(_BETAS), eps=_EPS, weight_decay=_WEIGHT_DECAY
        )
    elif arm == "arm_b_zipsr_legacy_metal_py":
        opt_kind = "legacy"
        opt = ZipSRAdamW(
            learning_rate=lambda s: float(lr_sched(s).item()),
            betas=_BETAS,
            eps=_EPS,
            weight_decay=_WEIGHT_DECAY,
            use_cautious=True,
            seed=seed,
        )
    else:
        opt = ZipSRAdamWMLX(
            learning_rate=lr_sched,
            betas=_BETAS,
            eps=_EPS,
            weight_decay=_WEIGHT_DECAY,
            use_cautious=True,
            seed=seed,
            emb_state_mode=emb_mode,
            emb_rowv_min_vocab=32000,
            use_cpp_extension=True,
            use_batch_primitive=True,
        )
        assert opt.using_cpp_extension is True

    trainer_fn: Any = None
    state_list: list[Any] = []
    trace_box = {"n": 0}
    if trainer_mode == "p1b_layerwise_optin":
        trainer_fn = opt.make_layerwise_compiled_trainer(
            model, experimental_p1b=True, use_chunked_ce=True, verify_donation=False
        )
    elif trainer_mode == "p1a_two_stage":
        trainer_fn = opt.make_compiled_trainer(
            model, lambda m, b: _loss_fn(mx, nn, m, b), max_grad_norm=clip_norm
        )
    elif arm in ("arm_d_zipsr_mlx_rowv_emb", "single_graph_qwen15b_seq64_noclip"):
        opt.init(model.trainable_parameters())
        mx.eval(opt.state)
        state_list = [model.state, opt.state]
        trainer_fn = _make_compiled_single_graph(
            mx, optim, model, opt, loss_and_grad, state_list, clip_norm, trace_box
        )

    _clear_cache(mx)
    _reset_peak(mx)
    losses: list[float] = []
    step_ms: list[float] = []
    val_curve: list[dict[str, Any]] = []
    active_trace: dict[str, int] = {}
    nan_count = 0
    t_wall0 = time.perf_counter()

    for s in range(steps):
        t0 = time.perf_counter()
        if trainer_mode == "p1b_layerwise_optin":
            lv, _info = trainer_fn(batches[s])
        elif trainer_mode == "p1a_two_stage":
            loss_a, _info = trainer_fn(batches[s])
            mx.eval(loss_a)
            lv = float(loss_a.item())
        elif state_list:
            loss_a = trainer_fn(batches[s])
            mx.eval(loss_a, state_list)
            lv = float(loss_a.item())
        else:
            loss_a, grads = loss_and_grad(model, batches[s])
            if clip_norm is not None:
                grads, _ = optim.clip_grad_norm(grads, max_norm=clip_norm)
            mx.eval(loss_a, grads)
            lv = float(loss_a.item())
            if opt_kind == "legacy":
                opt.step_model(model, grads, consume_grads=True)
            else:
                opt.update(model, grads)
                mx.eval(model.parameters(), opt.state)
            del grads
        gc.collect()
        if not math.isfinite(lv):
            nan_count += 1
        losses.append(lv)
        step_ms.append((time.perf_counter() - t0) * 1000.0)
        if val_every > 0 and ((s + 1) % val_every == 0 or s + 1 == steps):
            val_curve.append(
                {
                    "step": s + 1,
                    "wall_s": round(time.perf_counter() - t_wall0, 4),
                    "val_loss": _eval_val_loss(mx, nn, model, val_batch),
                }
            )
        if s + 1 in (1, 2, 3, 10, steps):
            active_trace[f"step_{s + 1}"] = _active_bytes(mx)

    wall_s = time.perf_counter() - t_wall0
    active_b = _active_bytes(mx)
    peak_b = max(_peak_bytes(mx), active_b)
    swap_after = read_macos_swap_used_mb()
    fair = evaluate_fair_validity(swap_before, swap_after, wired_limit_modified=False)
    conv = evaluate_convergence_metrics(
        val_curve,
        baseline_final_val_loss=None,
        target_val_loss=target_val_loss,
        steps=steps,
        seeds=n_seeds_total,
    )
    ext_info = probe_ext_capabilities() if opt_kind == "mlx_ext" else {}
    backend_actual = (
        "cpp_ext"
        if opt_kind == "mlx_ext"
        else ("metal_py" if opt_kind == "legacy" else "stock_mlx")
    )
    silicon = collect_silicon_metadata(
        mx,
        backend_actual=backend_actual,
        metal_compile_path=ext_info.get("metal_compile_path") if opt_kind == "mlx_ext" else None,
    )
    steady_ms = step_ms[2:] if len(step_ms) > 2 else step_ms
    med_ms = float(np.median(steady_ms))
    tok_per_s = round((float(seq_len) * 1000.0) / max(med_ms, 1e-6), 2)
    out: dict[str, Any] = {
        "arm": arm,
        "model_name": model_name,
        "seed": seed,
        "seq_len": seq_len,
        "steps": steps,
        "vocab_size": vocab_size,
        "vocab_shrunk": vocab_shrunk,
        "tier": classify_model_tier(n_params),
        "compute_dtype": "bfloat16",
        "optimizer_state_mode": emb_mode,
        "trainer_mode": trainer_mode,
        "grad_checkpoint": use_gc,
        "grad_clip_norm": clip_norm,
        "qkv_fused": False,
        "same_framework_control_id": _CONTROL_IDS.get(arm, arm),
        "total_params": n_params,
        "pre_load_active_bytes": pre_load_active,
        "cache_limit_mb": _CACHE_LIMIT_MB,
        "micro_loop_single_compile": False,
        "batch0_sha16": batch_digest,
        "zipsr_mlx_version": zipsr_ver,
        "using_cpp_extension": bool(opt_kind == "mlx_ext"),
        "compile_traces": int(trace_box["n"]) if state_list else None,
        "loss_step1": round(losses[0], 6),
        "loss_step10": round(losses[min(9, len(losses) - 1)], 6),
        "loss_step20": round(losses[19], 6) if len(losses) >= 20 else None,
        "loss_end": round(losses[-1], 6),
        "nan_or_inf_count": nan_count,
        "median_step_ms": round(med_ms, 3),
        "p95_step_ms": round(float(np.percentile(steady_ms, 95)), 3),
        "tokens_per_sec": tok_per_s,
        "wall_s": round(wall_s, 3),
        "wall_s_total": round(wall_s, 3),
        "active_bytes": active_b,
        "active_gib": round(active_b / (1024.0**3), 4),
        "peak_bytes": peak_b,
        "peak_gib": round(peak_b / (1024.0**3), 4),
        "peak_over_active": round(peak_b / max(active_b, 1), 4),
        "rss_gib": process_rss_gib(),
        "active_trace_bytes": active_trace,
        "active_drift_step10_minus_step3_bytes": (
            active_trace.get("step_10", active_b) - active_trace.get("step_3", active_b)
            if steps >= 10
            else None
        ),
        "hardware_scope": HARDWARE_SCOPE,
        "machine": silicon,
        **silicon,
        **fair,
        **conv,
    }
    if opt_kind in ("legacy", "mlx_ext"):
        out["memory_summary"] = opt.memory_summary()
    del model, opt, batches, val_batch
    _clear_cache(mx)
    return out


def _run_unique_token_0bit(models_root: Path) -> dict[str, Any]:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    import numpy as np
    from mlx.utils import tree_flatten
    from mlx_lm.utils import load_model

    from zipsr_mlx.core.oracle import step_adamw_bf16g_cpu_ref
    from zipsr_mlx.core.policy import ZipSRConfig, is_no_decay_param
    from zipsr_mlx.kernels._ext_loader import probe_ext_capabilities
    from zipsr_mlx.optim._shared import stable_param_seed
    from zipsr_mlx.optim.adamw import ZipSRAdamW
    from zipsr_mlx.optim.mlx_optimizer import ZipSRAdamWMLX

    _set_cache_limit(mx)
    _clear_cache(mx)
    assert _active_bytes(mx) == 0
    unique_ids = mx.array([100 + i for i in range(65)], dtype=mx.int32).reshape(1, -1)
    model_dir = models_root / "Qwen2.5-1.5B"
    model_a, _cfg = load_model(model_dir)
    vocab_size, vocab_shrunk = validate_model_vocab_unshrunk(
        model_dir / "config.json", _extract_model_vocab(model_a)
    )
    _cast_model_bfloat16(mx, model_a)
    loss, grads = nn.value_and_grad(model_a, lambda m, b: _loss_fn(mx, nn, m, b))(
        model_a, unique_ids
    )
    grads, _ = optim.clip_grad_norm(grads, max_norm=_GRAD_CLIP_NORM)
    mx.eval(loss, grads)
    flat_g = dict(tree_flatten(grads))
    trunk_keys = sorted(
        k
        for k, v in tree_flatten(model_a.trainable_parameters())
        if v.ndim == 2 and v.size % 128 == 0 and "embed_tokens" not in k and "lm_head" not in k
    )
    emb_keys = sorted(
        k for k, _ in tree_flatten(model_a.trainable_parameters()) if "embed_tokens" in k
    )
    oracle_keys = [k for k in trunk_keys if ("layers.0." in k or "layers.27." in k)]
    flat_p = dict(tree_flatten(model_a.trainable_parameters()))
    oracle_in = {
        k: (
            np.array(flat_p[k].view(mx.uint16), np.uint16).copy(),
            np.array(flat_g[k].view(mx.uint16), np.uint16).copy(),
        )
        for k in oracle_keys
    }
    opt_m = ZipSRAdamWMLX(
        learning_rate=_BASE_LR,
        betas=_BETAS,
        eps=_EPS,
        weight_decay=_WEIGHT_DECAY,
        use_cautious=True,
        seed=_SEED,
        emb_state_mode="fp32",
        use_cpp_extension=True,
        use_batch_primitive=True,
    )
    opt_m.update(model_a, grads)
    mx.eval(model_a.parameters(), opt_m.state)
    sha_m = {
        k: hashlib.sha256(
            (
                np.array(v.view(mx.uint16), np.uint16)
                if v.dtype == mx.bfloat16
                else np.array(v, np.float32)
            ).tobytes()
        ).hexdigest()
        for k, v in tree_flatten(model_a.trainable_parameters())
    }
    del model_a, opt_m, grads
    _clear_cache(mx)
    model_b, _cfg2 = load_model(model_dir)
    _cast_model_bfloat16(mx, model_b)
    opt_l = ZipSRAdamW(
        learning_rate=_BASE_LR,
        betas=_BETAS,
        eps=_EPS,
        weight_decay=_WEIGHT_DECAY,
        use_cautious=True,
        seed=_SEED,
    )
    opt_l.step_model(model_b, flat_g)
    sha_l = {
        k: hashlib.sha256(
            (
                np.array(v.view(mx.uint16), np.uint16)
                if v.dtype == mx.bfloat16
                else np.array(v, np.float32)
            ).tobytes()
        ).hexdigest()
        for k, v in tree_flatten(model_b.trainable_parameters())
    }
    del model_b, opt_l, flat_g
    _clear_cache(mx)
    oracle_ok = 0
    for k in oracle_keys:
        pu, gu = oracle_in.pop(k)
        nb = pu.size // 128
        wd = 0.0 if is_no_decay_param(k, tuple(pu.shape)) else _WEIGHT_DECAY
        cfg_k = ZipSRConfig(
            learning_rate=_BASE_LR,
            beta1=_BETAS[0],
            beta2=_BETAS[1],
            eps=_EPS,
            weight_decay=wd,
            use_cautious=True,
            seed=stable_param_seed(_SEED, k),
        )
        p_out, *_ = step_adamw_bf16g_cpu_ref(
            pu,
            gu,
            np.zeros(pu.size // 2, np.uint8),
            np.zeros(nb, np.float32),
            np.zeros(pu.size // 2, np.uint8),
            np.zeros(nb, np.float32),
            step=1,
            cfg=cfg_k,
        )
        oracle_ok += int(hashlib.sha256(p_out.tobytes()).hexdigest() == sha_m.get(k))
    ext_info = probe_ext_capabilities()
    silicon = collect_silicon_metadata(
        mx, backend_actual="cpp_ext", metal_compile_path=ext_info.get("metal_compile_path")
    )
    t_match = sum(1 for k in trunk_keys if sha_m.get(k) == sha_l.get(k))
    e_match = sum(1 for k in emb_keys if sha_m.get(k) == sha_l.get(k))
    return {
        "arm": "unique_token_0bit",
        "model_name": "Qwen2.5-1.5B",
        "vocab_size": vocab_size,
        "vocab_shrunk": vocab_shrunk,
        "trunk_leaves_total": len(trunk_keys),
        "trunk_leaves_match_legacy_0bit": t_match,
        "embed_match_legacy_0bit": e_match,
        "oracle_leaves_checked": len(oracle_keys),
        "oracle_leaves_match_0bit": oracle_ok,
        "all_pass": (
            t_match == len(trunk_keys)
            and e_match == len(emb_keys)
            and oracle_ok == len(oracle_keys)
        ),
        "wired_limit_modified": False,
        "machine": silicon,
        **silicon,
    }


def _run_subprocess_arms(args: argparse.Namespace, arms: tuple[str, ...]) -> int:
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    max_steps = max(args.max_steps or 0, 2000) if args.fair_long_run else args.max_steps
    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="zipsr_e2e_arms_") as td:
        for arm in arms:
            for seed in seeds if arm != "unique_token_0bit" else [seeds[0]]:
                key = arm if len(seeds) == 1 else f"{arm}__seed{seed}"
                arm_out = Path(td) / f"{key}.json"
                cmd = [
                    sys.executable,
                    "-B",
                    str(Path(__file__).resolve()),
                    "--arm",
                    arm,
                    "--models-root",
                    str(args.models_root.resolve()),
                    "--out",
                    str(arm_out),
                    "--val-every",
                    str(args.val_every),
                    "--seed",
                    str(seed),
                    "--n-seeds-total",
                    str(len(seeds)),
                ]
                if max_steps is not None:
                    cmd.extend(["--max-steps", str(max_steps)])
                if args.target_val_loss is not None:
                    cmd.extend(["--target-val-loss", str(args.target_val_loss)])
                print(f"[e2e] launching isolated subprocess: {key}", flush=True)
                proc = subprocess.run(cmd, env=env, text=True, check=False)
                if proc.returncode != 0:
                    return proc.returncode or 1
                results[key] = json.loads(arm_out.read_text(encoding="utf-8"))
    payload = {
        "schema": "zipsr_mlx_bench_e2e_offline_v2_6axis",
        "hardware_scope": HARDWARE_SCOPE,
        "wired_limit_modified": False,
        "seeds": seeds,
        "arms": results,
    }
    args.out.resolve().write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    _install_offline_guard()
    ap = argparse.ArgumentParser(description="Hard-offline 6-axis Apple Silicon E2E harness.")
    ap.add_argument("--models-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arm", choices=_ALL_ARMS, default=None)
    ap.add_argument("--arms", default="", help="Comma-separated subset of arms to run.")
    ap.add_argument("--run-all", action="store_true")
    ap.add_argument("--val-every", type=int, default=0)
    ap.add_argument("--target-val-loss", type=float, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--seeds", default="42")
    ap.add_argument("--seed", type=int, default=_SEED)
    ap.add_argument("--n-seeds-total", type=int, default=1)
    ap.add_argument("--fair-long-run", action="store_true")
    args = ap.parse_args(argv)

    if args.run_all or args.arms:
        chosen = (
            _ALL_ARMS
            if args.run_all
            else tuple(a.strip() for a in args.arms.split(",") if a.strip())
        )
        return _run_subprocess_arms(args, chosen)
    if args.arm is None:
        raise SystemExit("Pass --run-all, --arms <list>, or --arm <name>.")
    if args.arm == "unique_token_0bit":
        res = _run_unique_token_0bit(args.models_root.resolve())
    else:
        max_steps = max(args.max_steps or 0, 2000) if args.fair_long_run else args.max_steps
        res = _run_model_arm(
            args.arm,
            args.models_root.resolve(),
            max_steps=max_steps,
            val_every=args.val_every,
            target_val_loss=args.target_val_loss,
            seed=args.seed,
            n_seeds_total=args.n_seeds_total,
        )
    args.out.resolve().write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(
        f"[{res['arm']}] mode={res.get('trainer_mode', 'n/a')} active={res.get('active_gib', 'n/a')}GiB "
        f"peak={res.get('peak_gib', 'n/a')}GiB med={res.get('median_step_ms', 'n/a')}ms "
        f"swap_d={res.get('swap_delta_mb', 'n/a')}MB fair={res.get('fair_valid', 'n/a')}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
