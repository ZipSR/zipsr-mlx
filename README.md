<p align="center">
  <img alt="ZipSR-MLX — Masterless BF16 + 4-bit AdamW & INT8-UE8M0 Muon for Apple Silicon MLX" src="https://raw.githubusercontent.com/a2o-labs/zipsr-mlx/main/assets/banner.svg" width="780">
</p>

<p align="center">
  <a href="https://pypi.org/project/zipsr-mlx/"><img alt="PyPI" src="https://img.shields.io/pypi/v/zipsr-mlx?color=2b6cb0"></a>
  <a href="https://github.com/a2o-labs/zipsr-mlx/actions/workflows/ci-cpu.yml"><img alt="CI" src="https://github.com/a2o-labs/zipsr-mlx/actions/workflows/ci-cpu.yml/badge.svg"></a>
  <a href="https://github.com/a2o-labs/zipsr-mlx/blob/main/LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue.svg"></a>
  <a href="https://arxiv.org/abs/2612.32866"><img alt="arXiv:2612.32866" src="https://img.shields.io/badge/arXiv-2612.32866-b31b1b.svg"></a>
</p>

> [!IMPORTANT]
> ### When `zipsr-mlx` Wins vs When Stock `mx.compile` AdamW Is Faster
>
> - **Where `zipsr-mlx` wins**: Compressing persistent 2D/3D/4D trunk weight + optimizer state from **`12–16 B/p`** (FP32 AdamW) to **`3.0625 B/p`** (`ZipSRAdamW`) or **`~3.01 B/p`** (`ZipSRMuon`) with unbiased BF16 stochastic rounding — **preventing macOS unified-memory OOM and SSD swap cliffs** (e.g. `16 GB` M4 full-parameter `Qwen2.5-1.5B`, where `v0.1.3` peaks at **`10.262 GiB`** / **`1055–1094 ms/step`** vs stock `bf16_rtn` `11.921 GiB` / `1404.4 ms/step` and FP32 OOM, and runs `seq_len=512` with `grad_checkpoint` at `10.401 GiB`; or `64–512 GB` Max/Ultra `7B–70B` full-parameter runs) and avoiding BF16-RTN low-LR annealing dead zones.
> - **Where stock `mx.compile` AdamW can still be faster**: When stock BF16/FP32 `mlx.optimizers.AdamW` already fits **comfortably inside physical RAM without paging** (e.g. `0.5B` on `16 GB`, or short-sequence `1.5B` on **`24 GB+` Macs** where macOS sets Metal `recommendedMaxWorkingSetSize` to `16.0 GiB`). Because `mx.fast.metal_kernel` cannot donate buffers in-place (`ml-explore/mlx#2547`) and `v0.1.x` runs chunked `mx.eval()` outside full-step `mx.compile`, stock single-graph compiled BF16 AdamW can achieve lower in-RAM step latency on well-provisioned Macs until our `v0.2.0` C++ `Primitive` lands.
> - **Recommended `v0.1.4` setup on `16–24 GB` Macs**: Set **`mx.set_cache_limit(512 * 1024 * 1024)`**, pass **`consume_grads=True`** to `opt.step_model(model, grads, consume_grads=True); del grads`, use **`mlx>=0.30.1`** on Python `>=3.10` to unlock full in-place compiled FP32-island buffer donation (upstream `mlx <= 0.30.0` had an inverted `is_constant(i)` guard in `compiled.cpp`), pass explicit **`polar_express_variant="smooth_knee_8bit_1p02"`** when running `INT8-UE8M0` `ZipSRMuon` (aligned with `zipsr-adamw v0.2.9`), enable `grad_checkpoint(model.layers[0])` for longer sequences, and **do not** lower `mx.set_wired_limit` below live peak memory.

# ZipSR-MLX

Masterless **BF16 + stochastic rounding** and **4-bit block-128 NF4/Dyn4 AdamW** (**`3.0625 B/p`** persistent 2D/3D/4D trunk footprint; **`8.125 B/p`** per-step kernel read/write traffic with native BF16 gradients, `10.125 B/p` with FP32 gradients) plus **FTZ-safe INT8-RTN + UE8M0 `ZipSRMuon`** (`Polar Express`, `NorMuon`, fused `SG-1` CWD Metal 3.1 `Kernel 4`) for **Apple Silicon MLX** (`>=0.29`, Python `>=3.9`).

Apple Silicon Macs pair large unified memory (16–512 GB) with 120–800 GB/s shared bandwidth. Dropping persistent 2D/3D/4D (`SwitchLinear` MoE) weight + optimizer memory from **`12–16 B/p`** (FP32 AdamW) to **`3.0625 B/p`** (`2 B` BF16 weight + `1.0625 B` packed 4-bit `m`/`v` + block-128 scales) and cutting per-step optimizer kernel traffic from `~24–28 B/p` to **`8.125 B/p`** with native BF16 gradients (`5.0625 B/p` read + `3.0625 B/p` writeback, `~3.0x–3.4x` reduction; `10.125 B/p` with FP32 gradients) enables full-parameter fine-tuning well past FP32 unified-memory limits without low-rank adapters.

> Companion repositories: [`a2o-labs/zipsr-adamw`](https://github.com/a2o-labs/zipsr-adamw) (CUDA / ROCm Triton), [`a2o-labs/zipsr-silicon`](https://github.com/a2o-labs/zipsr-silicon) (ASIC / RTL), and [`arXiv:2612.32866`](https://arxiv.org/abs/2612.32866). Licensed under Apache-2.0.

<p align="center">
  <img alt="ZipSR-MLX Apple M4 16 GB Scaling Overview" src="https://raw.githubusercontent.com/a2o-labs/zipsr-mlx/main/assets/hero-mechanism.svg" width="840">
</p>

*Codebase footprint (`v0.1.4`): `2,999` physical Python LOC (`2,521` non-blank/non-comment) in core `src/zipsr_mlx/{__init__.py,core,kernels,optim}`, `3,294` shipped Python LOC (`+295` in `cli/`), `3,367` total `src/zipsr_mlx/**/*.py` LOC (`+73` in wheel-excluded `staging/`), plus `608` LOC in `src/zipsr_mlx/kernels/zipsr_metal.metal`.*

## Installation

Install directly from [PyPI](https://pypi.org/project/zipsr-mlx/) (on Apple Silicon macOS, automatically installs `mlx>=0.29`):

```bash
pip install zipsr-mlx
# Optional mlx-lm support:
pip install "zipsr-mlx[lm]"
```

Secondary install options (GitHub Release wheel or local source checkout):

```bash
# From the GitHub Release v0.1.4 wheel:
pip install https://github.com/a2o-labs/zipsr-mlx/releases/download/v0.1.4/zipsr_mlx-0.1.4-py3-none-any.whl

# Or from a local source checkout:
git clone https://github.com/a2o-labs/zipsr-mlx.git
cd zipsr-mlx
pip install .
pip install ".[lm]"
```

On Linux/x86_64, `zipsr-mlx` installs cleanly with zero `mlx` or PyTorch dependency so you can run the NumPy CPU oracle, static Metal hygiene checks, and ABI contract tests in CI.

## Custom Loop Quickstart (MLX / `mlx-lm` Models)

```python
import mlx.core as mx
import mlx.nn as nn
from zipsr_mlx import ZipSRAdamW

# Bound MLX's Metal freed-buffer cache pool (leave wired_limit at default on 16-24 GB Macs).
mx.set_cache_limit(512 * 1024 * 1024)

opt = ZipSRAdamW(
    learning_rate=lambda step0: 5e-5,  # float or 0-based callable(step0) -> float
    betas=(0.9, 0.999),
    eps=1e-8,
    weight_decay=0.01,
    use_cautious=True,
    eval_chunk_size=8,  # default 8; set 1 for per-leaf eval
)

for batch in loader:
    loss, grads = nn.value_and_grad(model, loss_fn)(model, batch)
    mx.eval(loss, grads)
    # consume_grads=True frees trunk gradients before large FP32 embedding updates.
    opt.step_model(model, grads, consume_grads=True)
    del grads

print(opt.learning_rate, opt.memory_summary())
# {"zipsr_tensors": 196, "zipsr_params": 1310195712,
#  "fp32_island_tensors": 142, "fp32_island_params": 233518592}
```

### `v0.1.4` API Boundaries, Memory Tuning & `v0.2` Roadmap

- **`v0.1.4` cross-backend `Smooth-Knee` `Polar Express` sync (zero Metal kernel / `PUBLIC_ABI` diff)**:
  - **Bit-exact alignment with `zipsr-adamw v0.2.9`**: `POLAR_EXPRESS_COEFFS` in `src/zipsr_mlx/optim/muon.py` adds optional prebaked `1.02` `"smooth_knee_8bit_1p02"` and `"smooth_knee_6bit_1p02"` enums (`30/30` IEEE-754 `float64` bit-identical to `zipsr-adamw v0.2.9`; zero extra state bytes, preserving shape-derived `3 + 1/128 + sizeof(v_dtype)/cols` 2D density and non-inferiority framing). `ZipSRMuonConfig` and `ZipSRMuon` keep default `"nanochat_prebaked_1p02"` for `100%` backward compatibility; for `INT8-UE8M0` `ZipSRMuon`, explicitly passing `polar_express_variant="smooth_knee_8bit_1p02"` is recommended (never double-divided by `1.01`/`1.02`; `float16` and `"smooth_knee_4bit_1p02"` hard-rejected with `ValueError`). Upgrading to **`mlx >= 0.30.1`** (Python `>= 3.10`) unlocks `T1-0` compiled FP32-island buffer donation.
- **`v0.1.3` memory & throughput fixes (preserved verbatim in `v0.1.4`, all `0-ULP` bit-exact)**:
  - **FP32 island donation order (`T1-0`) + giant-island fusion**: `_core` now returns `(w_new, m_new, v_new, w_new.astype(out_dtype))` so FP32 outputs align with FP32 inputs for `compiled_allocate_outputs` in-place donation on **`mlx>=0.30.1`** (saving up to `-2.61 GiB` Step 2+ / `-3.04 GiB` with `consume_grads=True` on `Qwen2.5-1.5B` `embed_tokens`; upstream `mlx<=0.30.0` had an inverted `is_constant(i)` guard in `compiled.cpp:131,156`). Giant FP32 islands (`>= 1M` elements) also compile with `shapeless=False`, fusing `g.astype(mx.float32)` into a single `Compiled` kernel for an immediate **`-0.869 GiB`** reduction even on `mlx 0.29.3`.
  - **In-place caller gradient release (`T1-3`) & 3-metric CLI telemetry**: `step_model(..., consume_grads=True)` recursively clears consumed gradient leaves from nested `dict`/`list` `grads` trees before entering large FP32 islands (**`-2.441 GiB`** on `Qwen2.5-1.5B`, total **`-3.310 GiB`** peak drop `13.572 -> 10.262 GiB` on `mlx 0.29.3`!). `zipsr-mlx-bench` adds `--cache-limit-mb` and reports `active_gib`, `peak_gib`, and `cache_gib`.
  - **Chunked `K`-leaf `mx.eval()` + per-chunk `model.update` (`T1-1`) & hoisted `step_u` (`T1-2`)**: `ZipSRAdamW(..., eval_chunk_size=8)` updates trunk layers in `K`-leaf chunks with immediate per-chunk `model.update` (preventing `+2.44 GiB` weight doubling), coalesces all small FP32 islands (`< 1M` elements, e.g. `141` norms/biases) into `1` chunk, keeps giant FP32 islands (`>= 1M`) at `K=1`, and splits static `dims_seed_flags` (`6` `uint32`s cached per parameter) from `2` step-shared `step_u` buffers (`196 -> 2` micro-allocations/step, `9` inputs unchanged).
  - **`ZipSRMuon` optimizer & Metal 3.1 `Kernel 4`**: Full `ZipSRMuon` optimizer with native BF16-grad INT8-RTN + UE8M0 `Kernel 2`, fused BF16-SR writeback `Kernel 4` (`12` static / `6` MLX slots, strict `SG-1` `(p_f32 * o_f32) > 0.0f` CWD), `Polar Express` (`nanochat_prebaked_1p02` default, `paper_v5_1p01_unbuffered_last`, plus optional prebaked `1.02` `smooth_knee_8bit_1p02` [recommended for `INT8-UE8M0` `ZipSRMuon`] and `smooth_knee_6bit_1p02`; FP16-forbidden, zero double division, 4-bit intentionally omitted), post-ortho `NorMuon` (`beta2=0.95`), explicit 2D whitelist `is_muon_2d_param`, and `state_dict()` / `load_state_dict()`.
- **`16–24 GB` M4 memory tuning**: Use **`mx.set_cache_limit(512 * 1024 * 1024)`** + **`consume_grads=True`** (leaving `wired_limit` at default) — verified on `16 GB` M4 `Qwen2.5-1.5B` at **`10.262 GiB` peak** (below the `10.67 GiB` 16 GB Metal working-set limit), **`1055.1 ms/step`** (`nocautious`, **`2.31x` vs `v0.1.2` / `4.06x` vs `v0.1.1`**) and **`1094.2 ms/step`** (`cautious`), plus `seq_len=512` with `grad_checkpoint(model.layers[0])` at **`10.401 GiB` peak** / `2.77 s/step`, `0` OOM. **Warning**: do **not** call `mx.set_wired_limit` below your measured peak (e.g. `0.75x` = `8.00 GiB` on `16 GB` M4 aborts with `kIOGPUCommandBufferCallbackErrorOutOfMemory`), and avoid raising `sysctl iogpu.wired_limit_mb` to `12288–14336`.
- **Custom loop vs `mlx_lm.tuner.trainer.train()`**: In `v0.1.x`, `ZipSRAdamW` and `ZipSRMuon` do **not** subclass `mlx.optimizers.Optimizer` and **cannot** be passed directly into `mlx_lm.tuner.trainer.train()` (which wraps `optimizer.update` inside `mx.compile`). Learning-rate callables follow MLX's `0`-based step convention (`step0 = 0, 1, ...`).
- **Automatic protections & 3D/4D MoE support**: 2D trunk weights and 3D/4D `SwitchLinear` MoE weights whose per-expert slice is block-128 aligned (`math.prod(shape[1:]) % 128 == 0`) use 4-bit ZipSR state; embeddings, final output heads, norms, MoE routers (`gate` / `shared_expert_gate`) / `.bias` / `.scales` / `.biases`, 3D/4D convolution paths, non-`bfloat16` weights (with a single-shot `float16` fallback warning), and unaligned tensors stay on a compiled FP32 island. Callers can customize routing via `fp32_island_fn` (hard alignment invariants remain enforced) and opt into bounded cautious scaling via `cautious_max_scale` (`None` default preserves `v0.1.0` 0-bit parity; `4.0` recommended for sparse/RL/noisy fine-tuning). 1D norms/biases skip weight decay; tied weights are deduplicated by object identity (`id(p)`) with on-demand FP32 summed gradients and unioned path protections; per-tensor Philox seeds use 64-bit FNV-1a.
- **Checkpointing**: fail-closed Schema v1 `state_dict()` / `load_state_dict()` returning pure JSON metadata (`meta`) and a flat MLX tensor dictionary (`tensors`, ready for `mx.save_safetensors` / `mx.load`, zero `pickle`), with atomic restore and pre-step shape/size/dtype validation.
- **`v0.2` Roadmap**: native `mlx.optimizers.Optimizer` subclass, compiled C++ MLX `Primitive` (`is_donatable()` + `copy_shared_buffer()`) zero-CoW donation path for full-step `mx.compile`, opt-in `emb_rowv` (`1.032 B/p`) embedding compression, `64–512 GB` Max/Ultra benchmarks, and long-horizon natural-corpus annealing comparisons against `BF16-RTN`, `mlx.optimizers.Adafactor`, and `mlx-lm` QLoRA.

## Verified Apple M4 (16 GB) Benchmarks

All measurements below were collected on an **Apple Mac mini M4 (16.0 GiB)** running **macOS 15.3.2**, **Python 3.9.6**, and **MLX 0.29.3** (`Device(gpu, 0)`, binary GiB = bytes / `1024^3`, `wired_limit` unmodified).

### 1. Isolated Optimizer Step Scaling (Synthetic 2D Trunk — Not Full-Loop `mlx-lm`)

> **Scope note**: Section 1 measures **isolated 2D transformer-trunk optimizer steps only** (no `233.5M`-param FP32 embedding island and no forward/backward activations). See Sections 2–3 below for end-to-end `mlx-lm` full-parameter training peaks and step latencies.

#### 1a. Stage-0 Optimizer Scaling (FP32 AdamW vs ZipSR Chunked `mx.eval`)

| Scale | Mode | Active (GiB) | Peak (GiB) | Peak / Active | Step (ms) | Effective GB/s |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `124M` | Stock FP32 AdamW | 1.85 | 3.902 | 2.109x | 167.8 | 20.69 |
| `124M` | ZipSR whole-graph CoW | 0.818 | 1.173 | 1.435x | 35.689 | 35.18 |
| `124M` | ZipSR chunked eval | 0.818 | 0.84 | 1.027x | 43.037 | 29.17 |
| `500M` | Stock FP32 AdamW | 7.451 | 14.262 | 1.914x | 10847.246 | 1.29 |
| `500M` | ZipSR whole-graph CoW | 3.29 | 4.716 | 1.434x | 144.227 | 35.1 |
| `500M` | ZipSR chunked eval | 3.29 | 3.334 | 1.014x | 145.41 | 34.82 |
| `1.5B` | Stock FP32 AdamW | 22.352 (est.) | OOM on 16 GB | -- | -- | -- |
| `1.5B` | ZipSR chunked eval | 9.868 | 9.957 | 1.009x | 420.636 | 36.11 |

- **In-RAM speedup vs swap-cliff avoidance**: When both arms fit in physical unified memory (`124M`), ZipSR chunked eval delivers **`3.90x` in-RAM step speedup** (`167.8 -> 43.037 ms`) and **`4.65x` lower peak** (`3.902 -> 0.84 GiB`). The **`74.6x`** speedup at `500M` (`10847.246 -> 145.41 ms`) reflects **avoiding the macOS unified-memory swap cliff** (FP32 AdamW hits `14.262 GiB` peak and collapses to `1.29 GB/s`), while `1.5B` completes in `9.957 GiB` peak (`1.009x`) where FP32 AdamW cannot fit.

#### 1b. Production `ZipSRAdamW.step_model` CLI Scaling (`zipsr-mlx-bench`, `v0.1.0` -> `v0.1.3`)

Measured directly with `zipsr-mlx-bench --scales 124m,500m,1.5b --cache-limit-mb 512` (isolated 2D transformer blocks `q/k/v/o` + SwiGLU `gate/up/down`; `v0.1.3` uses `eval_chunk_size=8` with per-chunk `model.update` and step-shared `step_u`):

| Scale | Params | Active (GiB) | `v0.1.2` Peak (ratio) | `v0.1.3` Peak (ratio) | `v0.1.3` Cache (GiB) | `v0.1.0` Median (ms) | `v0.1.2` Median (ms) | `v0.1.3` Median (ms) | Speedup vs `v0.1.0` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `124m` | 123.9M | 0.586 | 0.592 (1.010x) | **0.615 (1.050x)** | 0.308 | 119.73 | 124.32 | **106.94** | **1.12x** |
| `500m` | 503.3M | 2.373 | 2.385 (1.005x) | **2.433 (1.025x)** | 0.451 | 320.62 | 286.01 | **249.47** | **1.29x** |
| `1.5b` | 1420.3M | 6.700 | 6.739 (1.006x) | **6.884 (1.027x)** | 0.482 | 628.16 | 428.92 | **397.09** | **1.58x** |

### 2. Real `mlx-lm` `Qwen2.5-0.5B` Fair 4-Arm SFT (`r2` Leak-Free, 100 steps, `seq_len=128`)

All four arms start from **`0.000 GiB` baseline active memory** (temporary tokenizer-loading model freed and cache cleared prior to arm timing) and share identical hyperparameters: **10-step linear warmup (`0.1 * lr -> lr`) + cosine decay to `0.1 * lr`**, global L2 gradient clip **`1.0`**, `betas=(0.9, 0.999)`, `eps=1e-8`, `weight_decay=0.01`, `seed=42`. Step labels are strictly **1-based** (`Loss s90 = losses[89]`, `Loss s100 = losses[99]`).

| LR | Arm | Loss s1 | Loss s10 | Loss s50 | Loss s90 | Loss s100 | Active (GiB) | Peak (GiB) | Median ms/step | NaN/Inf |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2e-5` | `stock_adamw_fp32` | 4.9149 | 0.5283 | 0.0648 | 0.0011 | 0.1268 | 5.521 | 8.096 | 862.6 | 0 |
| `2e-5` | `stock_adamw_bf16_rtn` | 4.9133 | 0.5661 | 0.0153 | 0.0016 | 0.0730 | 2.761 | 4.084 | 504.3 | 0 |
| `2e-5` | `zipsr_mlx_nocautious` (`v0.1.0`) | 4.9133 | 0.9520 | 0.0678 | 0.0828 | 0.0713 | 2.800 | 6.763 | 709.2 | 0 |
| `2e-5` | `zipsr_mlx_cautious` (`v0.1.0`) | 4.9133 | 0.8989 | 0.0750 | 0.0836 | 0.0608 | 2.800 | 6.763 | 724.7 | 0 |
| `5e-5` | `stock_adamw_fp32` | 4.9149 | 0.7540 | 0.0062 | 0.0810 | 0.0380 | 5.521 | 8.096 | 863.1 | 0 |
| `5e-5` | `stock_adamw_bf16_rtn` | 4.9133 | 0.9755 | 0.1273 | 0.0113 | 0.1392 | 2.761 | 4.084 | 504.3 | 0 |
| `5e-5` | `zipsr_mlx_nocautious` (`v0.1.0`) | 4.9133 | 0.5813 | 0.0545 | 0.0782 | 0.0717 | 2.800 | 6.763 | 708.4 | 0 |
| `5e-5` | `zipsr_mlx_cautious` (`v0.1.0`) | 4.9133 | 0.5340 | 0.0479 | 0.0654 | 0.0639 | 2.800 | 6.763 | 724.4 | 0 |

**Honest engineering notes (`vs FP32` and `vs BF16-RTN`):**
- **vs `stock_adamw_fp32`**: Both `zipsr_mlx_cautious` and `zipsr_mlx_nocautious` converge cleanly with **0 NaN/Inf**, **`49.3%` lower steady-state active memory** (`2.800 vs 5.521 GiB`), **`16.5%` lower peak memory** (`6.763 vs 8.096 GiB`), and **`1.19x–1.22x` faster steps** (`708.4–724.7 ms vs 862.6–863.1 ms`).
- **vs `stock_adamw_bf16_rtn`**: At `0.5B`, the tied `151,936`-vocab embedding + norms place **`136.2M / 494.0M` params (`27.6%`)** on the `12 B/p` FP32-protected island (`168` ZipSR tensors = `357.8M`, `72.4%`; `122` FP32-island tensors = `136.2M`, `27.6%`), so `zipsr_mlx` steady-state active memory (`2.800 GiB`) sits close to `stock_adamw_bf16_rtn` (`2.761 GiB`, `6 B/p` pure BF16 states without FP32 embedding master weights). When `stock_adamw_bf16_rtn` fits comfortably in RAM (`4.084 GiB`), its single-graph compiled update (`504.3 ms/step`) is faster than `v0.1.0`'s per-leaf loop.
- **Why stochastic rounding matters**: On a 100-step memorization micro-SFT at `2e-5–5e-5`, naive BF16-RTN converges (though showing a step-20 spike to `3.9393` at `lr=5e-5` where `zipsr_mlx_cautious` stays at `0.2187`). The BF16 round-to-nearest ULP dead zone primarily manifests during long-horizon pretraining and low-LR cosine annealing, where unbiased stochastic rounding matches FP32 (see [`arXiv:2612.32866`](https://arxiv.org/abs/2612.32866)).

### 3. Real `mlx-lm` `Qwen2.5-1.5B` 16 GB M4 Fit Proof (`v0.1.0` -> `v0.1.3`, Leak-Free, 20 steps, `seq_len=64`, `lr=2e-5`)

| Arm | Loss s1 | Loss s10 | Loss s20 | Active (GiB) | Peak (GiB) | Cache (GiB) | Median ms/step | Mean ms/step | NaN/Inf |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `stock_adamw_bf16_rtn` (`v0.1.0`) | 4.3767 | 1.0206 | 2.4205 | 8.626 | 11.921 | -- | 1404.4 | -- | 0 |
| `zipsr_mlx_nocautious` (`v0.1.0`) | 4.3767 | 1.7087 | 2.5561 | 6.784 | 14.876 | -- | 8328.8 | -- | 0 |
| `zipsr_mlx_cautious` (`v0.1.0`) | 4.3767 | 1.3446 | 1.9092 | 6.784 | 14.876 | -- | 7815.1 | -- | 0 |
| `zipsr_mlx_nocautious` (`v0.1.1`) | 4.3767 | 1.7173 | 2.5994 | 6.784 | 13.572 | -- | 4278.8 | -- | 0 |
| `zipsr_mlx_cautious` (`v0.1.1`) | 4.3767 | 1.5681 | 2.0661 | 6.784 | 13.572 | -- | 4052.8 | -- | 0 |
| `zipsr_mlx_nocautious` (`v0.1.2`, `cache=512MB`) | 4.3767 | 1.6989 | 2.5373 | 6.784 | 13.572 | -- | 2438.2 | 2453.7 | 0 |
| `zipsr_mlx_cautious` (`v0.1.2`, default) | 4.3767 | 1.3527 | 2.0220 | 6.785 | 13.573 | -- | 2399.5 | 2460.7 | 0 |
| **`zipsr_mlx_nocautious` (`v0.1.3`, `consume_grads`, `K=8`, `cache=512MB`)** | **4.3767** | **1.6800** | **2.5475** | **6.784** | **10.262** | **0.869** | **1055.1** | **1056.9** | **0** |
| **`zipsr_mlx_cautious` (`v0.1.3`, `consume_grads`, `K=8`, `cache=512MB`)** | **4.3767** | **1.3385** | **2.0579** | **6.784** | **10.262** | **0.869** | **1094.2** | **1095.3** | **0** |
| `zipsr_mlx_cautious` (`v0.1.3`, **`seq_len=512` + `grad_checkpoint`**, 10 steps) | 1.6650 | 0.0723 | -- | 6.784 | **10.401** | 0.869 | **2771.5** | 2777.2 | 0 |

- **`v0.1.3` matched M4 breakthrough (`-3.310 GiB` peak, `2.19x–2.31x` vs `v0.1.2`, `3.70x–4.06x` vs `v0.1.1`)**: Under the identical `Qwen2.5-1.5B` model, hyperparameters, and `0.000 GiB` baseline on `16 GB` M4 (`mlx 0.29.3`, `wired_limit` untouched), `v0.1.3` (`consume_grads=True`, `eval_chunk_size=8`, `cache_limit=512 MiB`, giant-island `shapeless=False` fusion, hoisted `step_u`) cuts peak unified memory by **`-3.310 GiB` (`-24.4%`, `13.572 -> 10.262 GiB`, `1.513x` active — under `16 GB` M4's `10.67 GiB` Metal working-set threshold!)**: **`-0.869 GiB`** from fusing `g.astype(float32)` in the giant-island compiled kernel and **`-2.441 GiB`** from freeing trunk gradients before `embed_tokens`, with **`0.000 GiB`** chunk peak overhead and **`0-ULP`** identical Step 1–3 losses across all ablation arms (`loss_step1 = 4.376694`, `0` NaN/Inf). Dropping below `10.67 GiB` eliminates `16 GB` memory-pressure stalls, cutting median step latency to **`1055.1 ms`** (`nocautious`, `wall=21.27 s`) and **`1094.2 ms`** (`cautious`, `wall=22.05 s`) — beating even `stock_adamw_bf16_rtn` (`11.921 GiB`, `1404.4 ms`) on `16 GB` M4 and enabling **`seq_len=512` + `grad_checkpoint`** in **`10.401 GiB` peak** (`2771.5 ms/step`, loss `1.6650 -> 0.0723`, `0` NaN/Inf).
- **Important `mlx 0.29.3` vs `mlx >= 0.30.1` & `24 GB` M4 honesty note**: On `mlx v0.29.3..v0.30.0`, an upstream bug in `mlx/backend/common/compiled.cpp` (`is_donatable() && is_constant(i)` missing `!`, fixed in **`mlx v0.30.1`**) disables compiled buffer donation globally (verified via `mx.compile(sin(cos(a)))`); upgrading to **`mlx >= 0.30.1`** on Python `>= 3.10` activates `T1-0` FP32-island in-place donation for an **additional `-2.61` to `-3.04 GiB`** reduction (`~7.2–7.8 GiB` expected peak on `1.5B`). Conversely, on **`24 GB+` Macs** where `stock_adamw_bf16_rtn` (`11.921 GiB`) fits well below macOS's `16.0 GiB` Metal working-set limit without paging, stock single-graph `mx.compile` BF16 AdamW can still outpace `v0.1.x`'s chunked `mx.eval` loop in raw in-RAM step time until `v0.2.0` C++ `Primitive`.
- **Target hardware sweet spot**: A `16 GB` Mac mini M4 is our strictest stress and bit-exactness floor; `zipsr-mlx` targets **`16–24 GB`** capacity-bound fine-tuning and **`64–512 GB` M3/M4 Max & Ultra** workstations running `7B–70B` full-parameter continual pretraining / RLVR, where the FP32 embedding island shrinks below `<5%`.

## Live Metal 3.1 Bit-Exactness (`50/50` CPU, `14/14` Metal, `0-bit` SHA-256)

All golden vectors in [`tests/fixtures/golden_vectors.json`](tests/fixtures/golden_vectors.json), `muon_int8_e8m0_golden.json` (`5/5`), and `muon_bf16_sr_cwd_golden.json` (`20/20`) are verified `0`-bit identical between the NumPy CPU oracle and live Apple M4 Metal 3.1 execution (`50/50` CPU on Python 3.12 and `14/14` Metal tests pass on `v0.1.4`, macOS 15.3.2, Python 3.9.6, MLX 0.29.3 — including `30/30` IEEE-754 `float64` `smooth_knee_8bit_1p02`/`smooth_knee_6bit_1p02` parity and live M4 `ZipSRMuon` `smooth_knee_8bit_1p02` smoke, `T1` `eval_chunk_size=1/8` & `consume_grads=False/True` `0-ULP` parity, hoisted `dims_seed_flags`/`step_u` `0-bit` parity, `ZipSRMuon` `Kernel 4` strict `SG-1` CWD, `0` FP32 ULP across all 4 `v5_bf16g`/`v5_f32g` step-2 combinations, bounded `cautious_max_scale` `{None, 4.0, 8.0}`, single-`NaN` / all-`NaN` / `-0.0f` / cold-block checks, and 3D `(384, 256, 256)` MoE `SwitchLinear` + `(384, 512)` `.gate.` router checks):

| Kernel / Vector | SHA-256 (`4x16` hex) | Apple M4 Status |
| :--- | :--- | :--- |
| `philox4x32_7` | `916a4912f7e1beae:eb0a4325af8a8148:5f27b98689b1997b:5ea5c1f66bd54d72` | 0-bit exact |
| `bf16_sr_special` | `2bc977b227e77ef1:f6c185c17f5d696f:4f72d52631fc8a9c:c92a0d314c4ec2d2` | 0-bit exact |
| `muon_int8_ue8m0_edges` | `fd5c2733612cf837:e866004d9c97b981:9129df5bb804c2c4:fb42ae30dd3f8b29` | 0-bit exact |
| `adamw_block128_nf4_dyn4` | `2f19a6c5045337ec:d0093012a2e2edce:4d8e481ab38fa46a:9451cb67ce899d1f` | 0-bit exact |
| `muon_step1_3x200` (`is_first=True`, `(3, 200)`) | `c01a3fbac33a5a38:4a98a0201149af21:0910246fe13c98e0:bc84ecb6666ca446` | 0-bit exact |
| `muon_step2_3x200` (`is_first=False`, `beta=0.95`, `(3, 200)`) | `50faae742acb1d70:1cd918bd3be13c8f:14e9851a4834e5dd:9f6d327aa905cbf9` | 0-bit exact |

Key platform-level safeguards verified on real Apple M4 hardware:
1. **Valid MSL float literals & barrier uniformity**: `0.0f`/`1.0f` literals across all LUTs, uniform threadgroup barrier guards (`blk_id * 128u >= numel`), and `mem_flags::mem_threadgroup | mem_flags::mem_device` writeback fences.
2. **FTZ-immune Muon reduction & OCP MX sentinels**: `zipsr_muon_int8_ue8m0_kernel` reduces magnitudes in `threadgroup uint s_abs_bits[128]`, preserves normal-domain scaling through `1e-36`/`1e-37` subnormal dead zones (`exp2(24.0f)` rescaling when `beta != 0`), and encodes `NaN`/`Inf` blocks as the OCP MX UE8M0 `255` sentinel.
3. **Host-precomputed FP32 step scalars & sub-ULP decay**: computing `1.0 - beta1`, `1.0 - beta2`, and factored `lr_wd_host = lr * wd` (`w - lr_wd * w`) in FP64 on host before casting to FP32 eliminates both `1.0f - 0.9f` (`0x3dccccd0` vs `0x3dcccccd`) drift and the `1.0f - lr * wd == 1.0f` underflow dead zone at low annealing LRs (`lr=2e-6, wd=0.01`).
4. **Low-payload NaN preservation & MLX `0.33+` compile options**: `fp32_to_bf16_sr_u16` sets the quiet-NaN bit (`0x0040`) so low-payload NaNs (`0x7F800001`/`0xFF800001`) never collapse to `+/-Inf`; Metal kernel compilation detects `compile_options` (`{"math_mode": "safe"}`) for compatibility across MLX `0.29` through `0.33+`.

## Community Leaderboard (64 / 128 / 256 / 512 GB Macs Wanted)

Have an M3/M4 Max or M2/M3 Ultra? Run one command and submit your result to [`docs/LEADERBOARD.md`](docs/LEADERBOARD.md) via our [Benchmark Submission issue form](https://github.com/a2o-labs/zipsr-mlx/issues/new?template=benchmark_submission.yml):

```bash
zipsr-mlx-bench --cpu-selftest --scales 124m,500m,1.5b --emit-leaderboard-row
# Add 7b, 14b, or 32b on >=32 GB / 64 GB / 128 GB unified-memory Macs
```

## Optional C++ `Primitive` (Zero-CoW Donation Path)

A staged C++ MLX `Primitive` skeleton using `is_donatable()` + `copy_shared_buffer()` lives under `src/zipsr_mlx/staging/cpp_primitive/` (see `STAGING_MANIFEST.md`, excluded from the pure-Python `v0.1.x` wheel) for future zero-CoW in-place buffer reuse in `v0.2`.

## Repository Checks

```bash
ruff format --check src tests scripts
ruff check src tests scripts
python3 -B scripts/a2o_checkpatch.py --strict
pytest tests/cpu/ -v
pytest tests/metal/ -v   # on Apple Silicon macOS with MLX installed
```
