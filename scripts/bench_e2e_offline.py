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
"""Hard-offline end-to-end Apple Silicon verification harness for ZipSR-MLX."""

from __future__ import annotations

import argparse
import functools
import gc
import hashlib
import json
import math
import os
import platform
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Hard-offline gate MUST be checked and installed before importing ML/HF modules.
_CACHE_LIMIT_BYTES = 512 * 1024 * 1024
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

_ALL_ARMS: tuple[str, ...] = (
    "arm_a_stock_adamw_bf16_rtn",
    "arm_b_zipsr_legacy_metal_py",
    "arm_c_zipsr_mlx_fp32_emb",
    "arm_d_zipsr_mlx_rowv_emb",
    "arm_e_zipsr_mlx_rowv_seq512_gc",
    "tinyllama_1p1b_fp32",
    "tinyllama_1p1b_rowv",
    "qwen25_0p5b_fp32",
    "qwen25_0p5b_rowv",
    "unique_token_0bit",
)


def _install_offline_guard() -> None:
    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1":
        raise SystemExit(
            "OFFLINE_VERIFICATION_NO_NETWORK: set HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1"
        )

    def _blocked_connect(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("OFFLINE_VERIFICATION_NO_NETWORK")

    socket.socket.connect = _blocked_connect  # type: ignore[method-assign]
    socket.create_connection = _blocked_connect  # type: ignore[assignment]


def _sysctl_str(key: str) -> str:
    try:
        out = subprocess.check_output(["sysctl", "-n", key], text=True, stderr=subprocess.DEVNULL)
        return out.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _os_version() -> str:
    try:
        out = subprocess.check_output(
            ["sw_vers", "-productVersion"], text=True, stderr=subprocess.DEVNULL
        )
        return out.strip()
    except (OSError, subprocess.CalledProcessError):
        return platform.mac_ver()[0] or platform.release()


def _machine_info(mx: Any, zipsr_ver: str) -> dict[str, Any]:
    raw_mem = _sysctl_str("hw.memsize")
    ram_gib = round(int(raw_mem) / (1024.0**3), 1) if raw_mem.isdigit() else None
    dev_arch = None
    dev_info_fn = getattr(mx, "device_info", None)
    if callable(dev_info_fn):
        info = dev_info_fn()
        if isinstance(info, dict):
            dev_arch = info.get("architecture")
    return {
        "chip": _sysctl_str("machdep.cpu.brand_string"),
        "gpu_arch": dev_arch,
        "os_version": _os_version(),
        "ram_gib": ram_gib,
        "python_version": platform.python_version(),
        "mlx_version": str(getattr(mx, "__version__", "unknown")),
        "zipsr_mlx_version": zipsr_ver,
        "cache_limit_bytes": _CACHE_LIMIT_BYTES,
        "wired_limit_modified": False,
    }


def _active_bytes(mx: Any) -> int:
    fn = getattr(mx, "get_active_memory", None) or getattr(
        getattr(mx, "metal", None), "get_active_memory", None
    )
    return int(fn()) if callable(fn) else 0


def _peak_bytes(mx: Any) -> int:
    fn = getattr(mx, "get_peak_memory", None) or getattr(
        getattr(mx, "metal", None), "get_peak_memory", None
    )
    return int(fn()) if callable(fn) else 0


def _reset_peak(mx: Any) -> None:
    fn = getattr(mx, "reset_peak_memory", None) or getattr(
        getattr(mx, "metal", None), "reset_peak_memory", None
    )
    if callable(fn):
        fn()


def _clear_cache(mx: Any) -> None:
    gc.collect()
    fn = getattr(mx, "clear_cache", None) or getattr(
        getattr(mx, "metal", None), "clear_cache", None
    )
    if callable(fn):
        fn()


def _set_cache_limit(mx: Any) -> None:
    fn = getattr(mx, "set_cache_limit", None) or getattr(
        getattr(mx, "metal", None), "set_cache_limit", None
    )
    if callable(fn):
        fn(_CACHE_LIMIT_BYTES)


def _pure_mx_lr_schedule(mx: Any, base_lr: float, total_steps: int, warmup_steps: int) -> Any:
    """Return an mx.compile-compatible pure-mx LR schedule (1-based step 1..total_steps)."""
    min_lr = 0.1 * base_lr
    decay_steps = float(max(1, total_steps - warmup_steps))
    warmup_f = float(max(1, warmup_steps))
    min_a = mx.array(min_lr, dtype=mx.float32)
    span_a = mx.array(base_lr - min_lr, dtype=mx.float32)
    pi_a = mx.array(math.pi, dtype=mx.float32)
    half_a = mx.array(0.5, dtype=mx.float32)
    one_a = mx.array(1.0, dtype=mx.float32)
    zero_a = mx.array(0.0, dtype=mx.float32)

    def _sched(step: Any) -> Any:
        step_a = step.astype(mx.float32) if hasattr(step, "astype") else mx.array(step, mx.float32)
        step1 = step_a + one_a
        wu_frac = mx.minimum(one_a, step1 / mx.array(warmup_f, dtype=mx.float32))
        wu_lr = min_a + span_a * wu_frac
        prog = mx.minimum(
            one_a, mx.maximum(zero_a, (step1 - mx.array(warmup_f, dtype=mx.float32)) / decay_steps)
        )
        cos_lr = min_a + half_a * span_a * (one_a + mx.cos(pi_a * prog))
        if warmup_steps <= 0:
            return cos_lr
        return mx.where(step1 <= mx.array(float(warmup_steps), dtype=mx.float32), wu_lr, cos_lr)

    return _sched


def _load_token_ids(tok_dir: Path | None, seq_len: int, n_steps: int) -> list[int]:
    """Load deterministic token IDs from a local tokenizer.json or deterministic fallback."""
    ids: list[int] = []
    if tok_dir is not None and (tok_dir / "tokenizer.json").is_file():
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)  # nosec B615
        ids = [int(x) for x in tok.encode(_PUBLIC_CORPUS)]
        del tok
    if not ids:
        ids = [100 + ((i * 7 + 13) % 2000) for i in range(max(256, seq_len + n_steps * 4))]
    need = seq_len + 1 + n_steps * 4
    while len(ids) < need:
        ids = ids + ids
    return ids


def _make_batches(mx: Any, ids: list[int], seq_len: int, n_steps: int) -> list[Any]:
    mod = max(1, len(ids) - seq_len - 1)
    stride = max(1, mod // max(1, n_steps))
    out: list[Any] = []
    for s in range(n_steps):
        start = (s * stride) % mod
        out.append(mx.array(ids[start : start + seq_len + 1], dtype=mx.int32).reshape(1, -1))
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


def _make_compiled_step(
    mx: Any,
    optim: Any,
    model: Any,
    opt: Any,
    loss_and_grad: Any,
    state_list: list[Any],
    trace_box: dict[str, int],
) -> Any:
    @functools.partial(mx.compile, inputs=state_list, outputs=state_list)
    def _compiled_step(tok_b: Any) -> Any:
        trace_box["n"] += 1
        loss_v, grads_v = loss_and_grad(model, tok_b)
        grads_v, _ = optim.clip_grad_norm(grads_v, max_norm=_GRAD_CLIP_NORM)
        opt.update(model, grads_v)
        return loss_v

    return _compiled_step


def _sha256_16(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def _run_model_arm(arm: str, models_root: Path) -> dict[str, Any]:
    import mlx.core as mx

    _set_cache_limit(mx)
    _clear_cache(mx)
    pre_load_active = _active_bytes(mx)
    assert pre_load_active == 0, f"Expected 0 active bytes before model load, got {pre_load_active}"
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

    spec_map: dict[str, tuple[str, str, int, int, bool, bool]] = {
        "arm_a_stock_adamw_bf16_rtn": ("Qwen2.5-1.5B", "Qwen2.5-1.5B", 64, 20, False, False),
        "arm_b_zipsr_legacy_metal_py": ("Qwen2.5-1.5B", "Qwen2.5-1.5B", 64, 20, False, False),
        "arm_c_zipsr_mlx_fp32_emb": ("Qwen2.5-1.5B", "Qwen2.5-1.5B", 64, 20, False, False),
        "arm_d_zipsr_mlx_rowv_emb": ("Qwen2.5-1.5B", "Qwen2.5-1.5B", 64, 20, False, False),
        "arm_e_zipsr_mlx_rowv_seq512_gc": ("Qwen2.5-1.5B", "Qwen2.5-1.5B", 512, 10, True, False),
        "tinyllama_1p1b_fp32": ("TinyLlama-1.1B", "TinyLlama-1.1B", 64, 10, False, True),
        "tinyllama_1p1b_rowv": ("TinyLlama-1.1B", "TinyLlama-1.1B", 64, 10, False, True),
        "qwen25_0p5b_fp32": ("Qwen2.5-0.5B", "Qwen2.5-1.5B", 64, 10, False, False),
        "qwen25_0p5b_rowv": ("Qwen2.5-0.5B", "Qwen2.5-1.5B", 64, 10, False, False),
    }
    model_name, tok_name, seq_len, steps, use_gc, force_bf16 = spec_map[arm]
    ids = _load_token_ids(models_root / tok_name, seq_len, steps)
    batches = _make_batches(mx, ids, seq_len, steps)
    h = hashlib.sha256()
    for b in batches:
        h.update(np.array(b, dtype=np.int32).tobytes())
    batch_digest = h.hexdigest()[:16]
    _clear_cache(mx)
    assert _active_bytes(mx) >= 0
    _reset_peak(mx)

    model, _cfg = load_model(models_root / model_name)
    _ = force_bf16
    _cast_model_bfloat16(mx, model)
    _clear_cache(mx)
    _reset_peak(mx)
    if use_gc:
        grad_checkpoint(model.layers[0])

    n_params = sum(int(p.size) for _, p in tree_flatten(model.trainable_parameters()))
    lr_sched = _pure_mx_lr_schedule(mx, _BASE_LR, steps, _WARMUP_STEPS)
    loss_and_grad = nn.value_and_grad(model, lambda m, b: _loss_fn(mx, nn, m, b))

    opt_kind = "stock"
    opt: Any
    if arm == "arm_a_stock_adamw_bf16_rtn":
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
            seed=_SEED,
        )
    else:
        opt_kind = "mlx_ext"
        emb_mode = "row_v_int8_m" if "rowv" in arm else "fp32"
        opt = ZipSRAdamWMLX(
            learning_rate=lr_sched,
            betas=_BETAS,
            eps=_EPS,
            weight_decay=_WEIGHT_DECAY,
            use_cautious=True,
            seed=_SEED,
            emb_state_mode=emb_mode,
            emb_rowv_min_vocab=32000,
            use_cpp_extension=True,
            use_batch_primitive=True,
        )
        assert opt.using_cpp_extension is True, f"{arm}: expected using_cpp_extension=True"

    losses: list[float] = []
    step_ms: list[float] = []
    active_trace: dict[str, int] = {}
    nan_count = 0
    compile_traces = 0
    use_compiled_step = arm == "arm_d_zipsr_mlx_rowv_emb"
    step_fn: Any = None
    state_list: list[Any] = []
    if use_compiled_step:
        opt.init(model.trainable_parameters())
        mx.eval(opt.state)
        state_list = [model.state, opt.state]
        trace_box = {"n": 0}
        step_fn = _make_compiled_step(mx, optim, model, opt, loss_and_grad, state_list, trace_box)
    _clear_cache(mx)
    _reset_peak(mx)
    t_wall0 = time.perf_counter()

    for s in range(steps):
        t0 = time.perf_counter()
        if use_compiled_step:
            loss = step_fn(batches[s])
            mx.eval(loss, state_list)
            lv = float(loss.item())
            del loss
            compile_traces = int(trace_box["n"])
        else:
            loss, grads = loss_and_grad(model, batches[s])
            grads, _tnorm = optim.clip_grad_norm(grads, max_norm=_GRAD_CLIP_NORM)
            mx.eval(loss, grads)
            lv = float(loss.item())
            del loss, _tnorm
            if opt_kind == "legacy":
                opt.step_model(model, grads, consume_grads=True)
                del grads
            else:
                opt.update(model, grads)
                del grads
                mx.eval(model.parameters(), opt.state)
        gc.collect()
        if not math.isfinite(lv):
            nan_count += 1
        losses.append(lv)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        step_ms.append(dt_ms)
        if s + 1 in (1, 2, 3, 10, steps):
            active_trace[f"step_{s + 1}"] = _active_bytes(mx)

    wall_s = time.perf_counter() - t_wall0
    active_b = _active_bytes(mx)
    peak_b = _peak_bytes(mx)
    ext_info = probe_ext_capabilities() if opt_kind == "mlx_ext" else {}
    steady_ms = step_ms[2:] if len(step_ms) > 2 else step_ms
    out: dict[str, Any] = {
        "arm": arm,
        "model_name": model_name,
        "seq_len": seq_len,
        "steps": steps,
        "grad_checkpoint": use_gc,
        "total_params": n_params,
        "pre_load_active_bytes": pre_load_active,
        "batch0_sha16": batch_digest,
        "using_cpp_extension": bool(opt.using_cpp_extension) if opt_kind == "mlx_ext" else False,
        "metal_compile_path": ext_info.get("metal_compile_path") if opt_kind == "mlx_ext" else None,
        "compiled_step": use_compiled_step,
        "compile_traces": compile_traces if use_compiled_step else None,
        "wired_limit_modified": False,
        "loss_step1": round(losses[0], 6),
        "loss_step10": round(losses[min(9, len(losses) - 1)], 6),
        "loss_step20": round(losses[19], 6) if len(losses) >= 20 else None,
        "loss_end": round(losses[-1], 6),
        "nan_or_inf_count": nan_count,
        "median_step_ms": round(float(np.median(steady_ms)), 3),
        "p95_step_ms": round(float(np.percentile(steady_ms, 95)), 3),
        "wall_s": round(wall_s, 3),
        "active_bytes": active_b,
        "active_gib": round(active_b / (1024.0**3), 4),
        "active_gb": round(active_b / 1e9, 4),
        "peak_bytes": peak_b,
        "peak_gib": round(peak_b / (1024.0**3), 4),
        "peak_gb": round(peak_b / 1e9, 4),
        "active_trace_bytes": active_trace,
        "active_drift_step10_minus_step3_bytes": (
            active_trace.get("step_10", active_b) - active_trace.get("step_3", active_b)
            if steps >= 10
            else None
        ),
        "machine": _machine_info(mx, zipsr_ver),
    }
    if opt_kind in ("legacy", "mlx_ext"):
        out["memory_summary"] = opt.memory_summary()
    del model, opt, batches
    _clear_cache(mx)
    return out


def _hash_leaf_bytes(mx: Any, np_mod: Any, arr: Any) -> str:
    if arr.dtype == mx.bfloat16:
        raw = np_mod.array(arr.view(mx.uint16), dtype=np_mod.uint16).tobytes()
    else:
        raw = np_mod.array(arr, dtype=np_mod.float32).tobytes()
    return hashlib.sha256(raw).hexdigest()


def _run_unique_token_0bit(models_root: Path) -> dict[str, Any]:
    import mlx.core as mx

    _set_cache_limit(mx)
    _clear_cache(mx)
    assert _active_bytes(mx) == 0
    _reset_peak(mx)

    import mlx.nn as nn
    import mlx.optimizers as optim
    import numpy as np
    from mlx.utils import tree_flatten
    from mlx_lm.utils import load_model

    from zipsr_mlx import __version__ as zipsr_ver
    from zipsr_mlx.core.oracle import step_adamw_bf16g_cpu_ref
    from zipsr_mlx.core.policy import ZipSRConfig, is_no_decay_param
    from zipsr_mlx.kernels._ext_loader import probe_ext_capabilities
    from zipsr_mlx.optim._shared import stable_param_seed
    from zipsr_mlx.optim.adamw import ZipSRAdamW
    from zipsr_mlx.optim.mlx_optimizer import ZipSRAdamWMLX

    unique_ids = mx.array([100 + i for i in range(65)], dtype=mx.int32).reshape(1, -1)
    model_a, _cfg = load_model(models_root / "Qwen2.5-1.5B")
    _cast_model_bfloat16(mx, model_a)
    loss_and_grad = nn.value_and_grad(model_a, lambda m, b: _loss_fn(mx, nn, m, b))
    loss, grads = loss_and_grad(model_a, unique_ids)
    grads, _ = optim.clip_grad_norm(grads, max_norm=_GRAD_CLIP_NORM)
    mx.eval(loss, grads)
    flat_g_init = dict(tree_flatten(grads))
    trunk_keys = sorted(
        k
        for k, v in tree_flatten(model_a.trainable_parameters())
        if v.ndim == 2 and v.size % 128 == 0 and "embed_tokens" not in k and "lm_head" not in k
    )
    emb_keys = sorted(
        k for k, _ in tree_flatten(model_a.trainable_parameters()) if "embed_tokens" in k
    )
    oracle_keys = [k for k in trunk_keys if ("layers.0." in k or "layers.27." in k)]
    oracle_inputs: dict[str, tuple[Any, Any]] = {}
    flat_p_lookup = dict(tree_flatten(model_a.trainable_parameters()))
    for k in oracle_keys:
        oracle_inputs[k] = (
            np.array(flat_p_lookup[k].view(mx.uint16), dtype=np.uint16).copy(),
            np.array(flat_g_init[k].view(mx.uint16), dtype=np.uint16).copy(),
        )
    del flat_p_lookup

    opt_mlx = ZipSRAdamWMLX(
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
    assert opt_mlx.using_cpp_extension is True
    opt_mlx.update(model_a, grads)
    mx.eval(model_a.parameters(), opt_mlx.state)
    sha_mlx = {
        k: _hash_leaf_bytes(mx, np, v) for k, v in tree_flatten(model_a.trainable_parameters())
    }
    mem_sum = opt_mlx.memory_summary()
    del model_a, opt_mlx, grads
    _clear_cache(mx)

    model_b, _cfg2 = load_model(models_root / "Qwen2.5-1.5B")
    _cast_model_bfloat16(mx, model_b)
    opt_leg = ZipSRAdamW(
        learning_rate=_BASE_LR,
        betas=_BETAS,
        eps=_EPS,
        weight_decay=_WEIGHT_DECAY,
        use_cautious=True,
        seed=_SEED,
    )
    opt_leg.step_model(model_b, flat_g_init)
    sha_leg = {
        k: _hash_leaf_bytes(mx, np, v) for k, v in tree_flatten(model_b.trainable_parameters())
    }
    del model_b, opt_leg, flat_g_init
    _clear_cache(mx)

    trunk_match_leg = sum(1 for k in trunk_keys if sha_mlx.get(k) == sha_leg.get(k))
    emb_match_leg = sum(1 for k in emb_keys if sha_mlx.get(k) == sha_leg.get(k))

    # Stream CPU oracle verification across representative trunk leaves (all 7 shapes, 2 depths)
    # and compare exact 0-bit SHA-256 against ZipSRAdamWMLX output.
    oracle_checked = 0
    oracle_matched = 0
    for k in oracle_keys:
        p_u16, g_u16 = oracle_inputs.pop(k)
        numel = int(p_u16.size)
        nb = numel // 128
        wd = 0.0 if is_no_decay_param(k, tuple(p_u16.shape)) else _WEIGHT_DECAY
        cfg_k = ZipSRConfig(
            learning_rate=_BASE_LR,
            beta1=_BETAS[0],
            beta2=_BETAS[1],
            eps=_EPS,
            weight_decay=wd,
            use_cautious=True,
            seed=stable_param_seed(_SEED, k),
        )
        p_out, _mq, _ms, _vq, _vs = step_adamw_bf16g_cpu_ref(
            p_u16,
            g_u16,
            np.zeros(numel // 2, dtype=np.uint8),
            np.zeros(nb, dtype=np.float32),
            np.zeros(numel // 2, dtype=np.uint8),
            np.zeros(nb, dtype=np.float32),
            step=1,
            cfg=cfg_k,
        )
        oracle_sha = hashlib.sha256(p_out.tobytes()).hexdigest()
        oracle_checked += 1
        if oracle_sha == sha_mlx.get(k):
            oracle_matched += 1
        del p_u16, g_u16, p_out, _mq, _ms, _vq, _vs
        gc.collect()

    ext_info = probe_ext_capabilities()
    return {
        "arm": "unique_token_0bit",
        "model_name": "Qwen2.5-1.5B",
        "seq_len": 64,
        "using_cpp_extension": True,
        "metal_compile_path": ext_info.get("metal_compile_path"),
        "wired_limit_modified": False,
        "memory_summary": mem_sum,
        "trunk_leaves_total": len(trunk_keys),
        "trunk_leaves_match_legacy_0bit": trunk_match_leg,
        "embed_keys": emb_keys,
        "embed_match_legacy_0bit": emb_match_leg,
        "oracle_leaves_checked": oracle_checked,
        "oracle_leaves_match_0bit": oracle_matched,
        "oracle_scope": "layers.0 and layers.27 (all 7 projection shapes, 14 leaves)",
        "all_pass": (
            trunk_match_leg == len(trunk_keys)
            and emb_match_leg == len(emb_keys)
            and oracle_matched == oracle_checked
        ),
        "machine": _machine_info(mx, zipsr_ver),
    }


def _evaluate_checks(results: dict[str, Any]) -> dict[str, Any]:
    checks: dict[str, bool] = {}
    arm_b = results.get("arm_b_zipsr_legacy_metal_py", {})
    arm_c = results.get("arm_c_zipsr_mlx_fp32_emb", {})
    arm_d = results.get("arm_d_zipsr_mlx_rowv_emb", {})
    arm_e = results.get("arm_e_zipsr_mlx_rowv_seq512_gc", {})
    tl_fp = results.get("tinyllama_1p1b_fp32", {})
    tl_rv = results.get("tinyllama_1p1b_rowv", {})
    qw_fp = results.get("qwen25_0p5b_fp32", {})
    qw_rv = results.get("qwen25_0p5b_rowv", {})
    u0 = results.get("unique_token_0bit", {})

    if arm_b and arm_c:
        lb = float(arm_b["loss_step20"])
        lc = float(arm_c["loss_step20"])
        checks["arm_c_faster_than_arm_b"] = float(arm_c["median_step_ms"]) < float(
            arm_b["median_step_ms"]
        )
        checks["arm_c_loss20_rel_diff_lt_1e3"] = abs(lc - lb) / max(abs(lb), 1e-12) < 1e-3
    if arm_c and arm_d:
        checks["arm_d_active_le_4p80_gib"] = float(arm_d["active_gib"]) <= 4.80
        checks["arm_d_median_lt_1000_ms"] = float(arm_d["median_step_ms"]) < 1000.0
    if arm_e:
        checks["arm_e_zero_nan"] = int(arm_e["nan_or_inf_count"]) == 0
        checks["arm_e_zero_drift_step10_step3"] = (
            arm_e["active_drift_step10_minus_step3_bytes"] == 0
        )
    if tl_fp and tl_rv:
        checks["tinyllama_emb_rowv_tensors_eq_2"] = (
            tl_rv.get("memory_summary", {}).get("emb_rowv_tensors") == 2
        )
        checks["tinyllama_loss_descends"] = float(tl_rv["loss_step10"]) < float(tl_rv["loss_step1"])
        checks["tinyllama_peak_drop_ge_0p75_gib"] = (
            float(tl_fp["peak_gib"]) - float(tl_rv["peak_gib"])
        ) >= 0.75
    if qw_fp and qw_rv:
        checks["qwen05b_emb_rowv_tensors_eq_1"] = (
            qw_rv.get("memory_summary", {}).get("emb_rowv_tensors") == 1
        )
        checks["qwen05b_loss_descends"] = float(qw_rv["loss_step10"]) < float(qw_rv["loss_step1"])
        checks["qwen05b_peak_drop_ge_1p1_gib"] = (
            float(qw_fp["peak_gib"]) - float(qw_rv["peak_gib"])
        ) >= 1.1
        checks["qwen05b_zero_leak"] = qw_rv["active_drift_step10_minus_step3_bytes"] == 0
    if u0:
        checks["unique_token_0bit_pass"] = bool(u0.get("all_pass"))
    return checks


def _run_all(models_root: Path, out_path: Path, arms: tuple[str, ...]) -> int:
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    script_path = str(Path(__file__).resolve())
    results: dict[str, Any] = {}
    machine_meta: dict[str, Any] | None = None

    with tempfile.TemporaryDirectory(prefix="zipsr_e2e_arms_") as td:
        for arm in arms:
            arm_out = Path(td) / f"{arm}.json"
            cmd = [
                sys.executable,
                "-B",
                script_path,
                "--arm",
                arm,
                "--models-root",
                str(models_root),
                "--out",
                str(arm_out),
            ]
            print(f"[e2e] launching isolated subprocess: {arm}", flush=True)
            proc = subprocess.run(cmd, env=env, text=True, check=False)
            if proc.returncode != 0:
                print(f"[e2e] ERROR: arm {arm} exited with {proc.returncode}", file=sys.stderr)
                return proc.returncode or 1
            data = json.loads(arm_out.read_text(encoding="utf-8"))
            if machine_meta is None:
                machine_meta = data.get("machine")
            results[arm] = data

    arm_c = results.get("arm_c_zipsr_mlx_fp32_emb")
    arm_d = results.get("arm_d_zipsr_mlx_rowv_emb")
    deltas: dict[str, Any] = {}
    if arm_c and arm_d:
        diff_b = int(arm_c["active_bytes"]) - int(arm_d["active_bytes"])
        deltas["arm_c_minus_arm_d_active_bytes"] = diff_b
        deltas["arm_c_minus_arm_d_active_gib"] = round(diff_b / (1024.0**3), 4)
        deltas["arm_c_minus_arm_d_active_gb_decimal"] = round(diff_b / 1e9, 4)

    payload = {
        "schema": "zipsr_mlx_bench_e2e_offline_v1",
        "offline_guard": {
            "hf_hub_offline": True,
            "transformers_offline": True,
            "socket_connect_blocked": True,
        },
        "hyperparams": {
            "base_lr": _BASE_LR,
            "warmup_steps": _WARMUP_STEPS,
            "schedule": "pure_mx_linear_warmup_cosine_to_0.1lr",
            "betas": list(_BETAS),
            "eps": _EPS,
            "weight_decay": _WEIGHT_DECAY,
            "grad_clip_norm": _GRAD_CLIP_NORM,
            "seed": _SEED,
            "cache_limit_bytes": _CACHE_LIMIT_BYTES,
        },
        "wired_limit_modified": False,
        "machine": machine_meta,
        "deltas": deltas,
        "checks": _evaluate_checks(results),
        "arms": results,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"checks": payload["checks"], "deltas": deltas}, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    _install_offline_guard()
    ap = argparse.ArgumentParser(description="Hard-offline Apple Silicon E2E harness.")
    ap.add_argument("--models-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arm", choices=_ALL_ARMS, default=None)
    ap.add_argument("--run-all", action="store_true")
    args = ap.parse_args(argv)

    if args.run_all:
        return _run_all(args.models_root.resolve(), args.out.resolve(), _ALL_ARMS)
    if args.arm is None:
        raise SystemExit("Pass either --run-all or --arm <name>.")
    if args.arm == "unique_token_0bit":
        res = _run_unique_token_0bit(args.models_root.resolve())
    else:
        res = _run_model_arm(args.arm, args.models_root.resolve())
    args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(
        f"[{res['arm']}] ext={res.get('using_cpp_extension')} "
        f"active={res.get('active_gib', 'n/a')}GiB peak={res.get('peak_gib', 'n/a')}GiB "
        f"med={res.get('median_step_ms', 'n/a')}ms",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
