<p align="center">
  <img alt="ZipSR-MLX — Masterless BF16 + 4-bit AdamW & INT8-UE8M0 Muon for Apple Silicon MLX" src="https://raw.githubusercontent.com/a2o-labs/zipsr-mlx/main/assets/banner.svg" width="780">
</p>

<p align="center">
  <a href="https://pypi.org/project/zipsr-mlx/"><img alt="PyPI" src="https://img.shields.io/pypi/v/zipsr-mlx?color=2b6cb0"></a>
  <a href="https://github.com/a2o-labs/zipsr-mlx/actions/workflows/ci-cpu.yml"><img alt="CI" src="https://github.com/a2o-labs/zipsr-mlx/actions/workflows/ci-cpu.yml/badge.svg"></a>
  <a href="https://github.com/a2o-labs/zipsr-mlx/blob/main/LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue.svg"></a>
  <a href="https://arxiv.org/abs/2612.32866"><img alt="arXiv:2612.32866" src="https://img.shields.io/badge/arXiv-2612.32866-b31b1b.svg"></a>
</p>

# ZipSR-MLX

Masterless **BF16 + stochastic rounding** and **4-bit block-128 NF4/Dyn4 AdamW** (**`3.0625 B/p`** persistent 2D/3D/4D trunk footprint; **`8.125 B/p`** per-step kernel read/write traffic with native BF16 gradients, `10.125 B/p` with FP32 gradients) plus **FTZ-safe INT8-RTN + UE8M0 Muon primitive** Metal 3.1 kernels for **Apple Silicon MLX** (`>=0.29`, Python `>=3.9`).

Apple Silicon Macs pair large unified memory (16–512 GB) with 120–800 GB/s shared bandwidth. Dropping persistent 2D/3D/4D (`SwitchLinear` MoE) weight + optimizer memory from **`12–16 B/p`** (FP32 AdamW) to **`3.0625 B/p`** (`2 B` BF16 weight + `1.0625 B` packed 4-bit `m`/`v` + block-128 scales) and cutting per-step optimizer kernel traffic from `~24–28 B/p` to **`8.125 B/p`** with native BF16 gradients (`5.0625 B/p` read + `3.0625 B/p` writeback, `~3.0x–3.4x` reduction; `10.125 B/p` with FP32 gradients) enables full-parameter fine-tuning well past FP32 unified-memory limits without low-rank adapters.

> Companion repositories: [`a2o-labs/zipsr-adamw`](https://github.com/a2o-labs/zipsr-adamw) (CUDA / ROCm Triton), [`a2o-labs/zipsr-silicon`](https://github.com/a2o-labs/zipsr-silicon) (ASIC / RTL), and [`arXiv:2612.32866`](https://arxiv.org/abs/2612.32866). Licensed under Apache-2.0.

<p align="center">
  <img alt="ZipSR-MLX Apple M4 16 GB v0.1.2 Scaling Overview" src="https://raw.githubusercontent.com/a2o-labs/zipsr-mlx/main/assets/hero-mechanism.svg" width="840">
</p>

*Codebase footprint (`v0.1.2`): `2,056` physical Python LOC (`1,685` non-blank/non-comment) in core `src/zipsr_mlx/{__init__.py,core,kernels,optim}`, `2,315` shipped Python LOC (`+259` in `cli/`), `2,388` total `src/zipsr_mlx/**/*.py` LOC (`+73` in wheel-excluded `staging/`), plus `575` LOC in `src/zipsr_mlx/kernels/zipsr_metal.metal`.*

## Installation

Install directly from [PyPI](https://pypi.org/project/zipsr-mlx/) (on Apple Silicon macOS, automatically installs `mlx>=0.29`):

```bash
pip install zipsr-mlx
# Optional mlx-lm support:
pip install "zipsr-mlx[lm]"
```

Secondary install options (GitHub Release wheel or local source checkout):

```bash
# From the GitHub Release v0.1.2 wheel:
pip install https://github.com/a2o-labs/zipsr-mlx/releases/download/v0.1.2/zipsr_mlx-0.1.2-py3-none-any.whl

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

opt = ZipSRAdamW(
    learning_rate=lambda step0: 5e-5,  # float or 0-based callable(step0) -> float
    betas=(0.9, 0.999),
    eps=1e-8,
    weight_decay=0.01,
    use_cautious=True,
)

for batch in loader:
    loss, grads = nn.value_and_grad(model, loss_fn)(model, batch)
    mx.eval(loss, grads)
    opt.step_model(model, grads)  # or pass explicit lr=lr_t

print(opt.learning_rate, opt.memory_summary())
# {"zipsr_tensors": 196, "zipsr_params": 1310195712,
#  "fp32_island_tensors": 142, "fp32_island_params": 233518592}
```

### `v0.1.2` API Boundaries, Memory Tuning & `v0.2` Roadmap

- **`v0.1.2` runtime & kernel improvements**: `step_model` updates 4-bit BF16 trunk groups first and FP32 islands last (sorted ascending by `size`, preserving per-leaf `model.update` + immediate `del`); `fparams` are hoisted to `2` arrays per step (decay and no-decay) with per-parameter cached `(dims, seed_lo, seed_hi)`; exact `"gate"` routers under MoE contexts are protected unconditionally (`>256` experts) with a `min(shape) <= 512` non-MoE fallback; and Metal Kernel 3 runs `64` threads x `2` elements (`simd_sum(uint)`, `NaN`-guarded `simd_max`, `lane == 0u` + `simd_broadcast_first`, `2` barriers, `s_red[4]` / `s_red_u[2]`, exact `0-bit` cold-block skip only when `wd == 0`, finite non-`-0.0` weights, zero grad, and zero state).
- **`16 GB` M4 memory tuning (measured on `Qwen2.5-1.5B`)**: Use **`mx.set_cache_limit(512 * 1024 * 1024)`** (leaving `wired_limit` at default) to bound freed-buffer retention — verified at `2.44 s/step` (`nocautious`, **`1.75x` vs `v0.1.1`**), `peak=13.57 GB`, `0` OOM. **Warning**: do **not** call `mx.set_wired_limit` with `0.75x` (`8.00 GiB`) or `1.0x` (`10.67 GiB`) `max_recommended_working_set_size` on `16 GB` M4 when running `Qwen2.5-1.5B` (peak `13.57 GB`), as both immediately abort with `kIOGPUCommandBufferCallbackErrorOutOfMemory`; only cap `wired_limit` when peak memory fits comfortably under the limit. Likewise avoid raising `sysctl iogpu.wired_limit_mb` to `12288–14336`, which starves macOS page cache and triggers swap thrashing.
- **Custom loop vs `mlx_lm.tuner.trainer.train()`**: `ZipSRAdamW` evaluates and updates each parameter leaf immediately (`mx.eval` + per-leaf `model.update` + `del param`) so isolated optimizer steps stay at `peak/active = 1.012x–1.022x` instead of doubling via whole-graph copy-on-write, while fusing FP32-island updates via `mx.compile(..., shapeless=True)` and accepting native BF16 gradients (`8.125 B/p` Metal traffic). In `v0.1.x`, `ZipSRAdamW` does **not** subclass `mlx.optimizers.Optimizer` and **cannot** be passed directly into `mlx_lm.tuner.trainer.train()` (which wraps `optimizer.update` inside `mx.compile`). Learning-rate callables follow MLX's `0`-based step convention (`step0 = 0, 1, ...`).
- **Automatic protections & 3D/4D MoE support**: 2D trunk weights and 3D/4D `SwitchLinear` MoE weights whose per-expert slice is block-128 aligned (`math.prod(shape[1:]) % 128 == 0`) use 4-bit ZipSR state; embeddings, final output heads, norms, MoE routers (`gate` / `shared_expert_gate`) / `.bias` / `.scales` / `.biases`, 3D/4D convolution paths, non-`bfloat16` weights (with a single-shot `float16` fallback warning), and unaligned tensors stay on a compiled FP32 island. Callers can customize routing via `fp32_island_fn` (hard alignment invariants remain enforced) and opt into bounded cautious scaling via `cautious_max_scale` (`None` default preserves `v0.1.0` 0-bit parity; `4.0` recommended for sparse/RL/noisy fine-tuning). 1D norms/biases skip weight decay; tied weights are deduplicated by object identity (`id(p)`) with on-demand FP32 summed gradients and unioned path protections; per-tensor Philox seeds use 64-bit FNV-1a.
- **Muon primitive kernel (not a full optimizer wrapper)**: `v0.1.x` ships the FTZ-safe INT8-RTN + UE8M0 Metal 3.1 kernel (`launch_muon_int8`) and CPU reference (`step_muon_int8_cpu_ref`), not a full `ZipSRMuon` optimizer class with Newton-Schulz orthogonalization.
- **Checkpointing (shipped in `v0.1.1`)**: fail-closed Schema v1 `state_dict()` / `load_state_dict()` returning pure JSON metadata (`meta`) and a flat MLX tensor dictionary (`tensors`, ready for `mx.save_safetensors` / `mx.load`, zero `pickle`), with atomic restore and pre-step shape/size/dtype validation.
- **`v0.2` Roadmap**: native `mlx.optimizers.Optimizer` subclass, compiled C++ MLX `Primitive` (`is_donatable()` + `copy_shared_buffer()`) zero-CoW donation path, `ZipSRMuon` wrapper, `64–512 GB` Max/Ultra benchmarks, and long-horizon natural-corpus annealing comparisons against `BF16-RTN`, `mlx.optimizers.Adafactor`, and `mlx-lm` QLoRA.

## Verified Apple M4 (16 GB) Benchmarks

All measurements below were collected on an **Apple Mac mini M4 (16 GB)** running **macOS 15.3.2**, **Python 3.9.6**, and **MLX 0.29.3** (`Device(gpu, 0)`).

### 1. Isolated Optimizer Step Scaling (Synthetic `mx.eval` & `zipsr-mlx-bench` CLI)

#### 1a. Stage-0 Optimizer Scaling (FP32 AdamW vs ZipSR Chunked `mx.eval`)

| Scale | Mode | Active (GB) | Peak (GB) | Peak / Active | Step (ms) | Effective GB/s |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `124M` | Stock FP32 AdamW | 1.85 | 3.902 | 2.109x | 167.8 | 20.69 |
| `124M` | ZipSR whole-graph CoW | 0.818 | 1.173 | 1.435x | 35.689 | 35.18 |
| `124M` | ZipSR chunked eval | 0.818 | 0.84 | 1.027x | 43.037 | 29.17 |
| `500M` | Stock FP32 AdamW | 7.451 | 14.262 | 1.914x | 10847.246 | 1.29 |
| `500M` | ZipSR whole-graph CoW | 3.29 | 4.716 | 1.434x | 144.227 | 35.1 |
| `500M` | ZipSR chunked eval | 3.29 | 3.334 | 1.014x | 145.41 | 34.82 |
| `1.5B` | Stock FP32 AdamW | 22.352 (est.) | OOM on 16 GB | -- | -- | -- |
| `1.5B` | ZipSR chunked eval | 9.868 | 9.957 | 1.009x | 420.636 | 36.11 |

- **In-RAM speedup vs swap-cliff avoidance**: When both arms fit in physical unified memory (`124M`), ZipSR chunked eval delivers **`3.90x` in-RAM step speedup** (`167.8 -> 43.037 ms`) and **`4.65x` lower peak** (`3.902 -> 0.84 GB`). The **`74.6x`** speedup at `500M` (`10847.246 -> 145.41 ms`) reflects **avoiding the macOS unified-memory swap cliff** (FP32 AdamW hits `14.262 GB` peak and collapses to `1.29 GB/s`), while `1.5B` completes in `9.957 GB` peak (`1.009x`) where FP32 AdamW cannot fit.

#### 1b. Production `ZipSRAdamW.step_model` CLI Scaling (`zipsr-mlx-bench`, `v0.1.0` vs `v0.1.2`)

Measured directly with `zipsr-mlx-bench --scales 124m,500m,1.5b` (standard transformer blocks `q/k/v/o` + SwiGLU `gate/up/down`, per-leaf `groups.pop(0)` + `del param` releasing old weight buffers immediately):

| Scale | Params | Active (GB) | `v0.1.0` Peak (GB, ratio) | `v0.1.2` Peak (GB, ratio) | `v0.1.0` Median (ms) | `v0.1.2` Median (ms) | Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `124m` | 123.9M | 0.586 | 0.599 (1.022x) | **0.592 (1.010x)** | 119.73 | 124.32 | 0.96x |
| `500m` | 503.3M | 2.373 | 2.401 (1.012x) | **2.385 (1.005x)** | 320.62 | **286.01** | **1.12x** |
| `1.5b` | 1420.3M | 6.700 | 6.791 (1.014x) | **6.739 (1.006x)** | 628.16 | **428.92** | **1.46x** |

### 2. Real `mlx-lm` `Qwen2.5-0.5B` Fair 4-Arm SFT (`r2` Leak-Free, 100 steps, `seq_len=128`)

All four arms start from **`0.000 GB` baseline active memory** (temporary tokenizer-loading model freed and cache cleared prior to arm timing) and share identical hyperparameters: **10-step linear warmup (`0.1 * lr -> lr`) + cosine decay to `0.1 * lr`**, global L2 gradient clip **`1.0`**, `betas=(0.9, 0.999)`, `eps=1e-8`, `weight_decay=0.01`, `seed=42`. Step labels are strictly **1-based** (`Loss s90 = losses[89]`, `Loss s100 = losses[99]`).

| LR | Arm | Loss s1 | Loss s10 | Loss s50 | Loss s90 | Loss s100 | Active (GB) | Peak (GB) | Median ms/step | NaN/Inf |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2e-5` | `stock_adamw_fp32` | 4.9149 | 0.5283 | 0.0648 | 0.0011 | 0.1268 | 5.521 | 8.096 | 862.6 | 0 |
| `2e-5` | `stock_adamw_bf16_rtn` | 4.9133 | 0.5661 | 0.0153 | 0.0016 | 0.0730 | 2.761 | 4.084 | 504.3 | 0 |
| `2e-5` | `zipsr_mlx_nocautious` | 4.9133 | 0.9520 | 0.0678 | 0.0828 | 0.0713 | 2.800 | 6.763 | 709.2 | 0 |
| `2e-5` | `zipsr_mlx_cautious` | 4.9133 | 0.8989 | 0.0750 | 0.0836 | 0.0608 | 2.800 | 6.763 | 724.7 | 0 |
| `5e-5` | `stock_adamw_fp32` | 4.9149 | 0.7540 | 0.0062 | 0.0810 | 0.0380 | 5.521 | 8.096 | 863.1 | 0 |
| `5e-5` | `stock_adamw_bf16_rtn` | 4.9133 | 0.9755 | 0.1273 | 0.0113 | 0.1392 | 2.761 | 4.084 | 504.3 | 0 |
| `5e-5` | `zipsr_mlx_nocautious` | 4.9133 | 0.5813 | 0.0545 | 0.0782 | 0.0717 | 2.800 | 6.763 | 708.4 | 0 |
| `5e-5` | `zipsr_mlx_cautious` | 4.9133 | 0.5340 | 0.0479 | 0.0654 | 0.0639 | 2.800 | 6.763 | 724.4 | 0 |

**Honest engineering notes (`vs FP32` and `vs BF16-RTN`):**
- **vs `stock_adamw_fp32`**: Both `zipsr_mlx_cautious` and `zipsr_mlx_nocautious` converge cleanly with **0 NaN/Inf**, **`49.3%` lower steady-state active memory** (`2.800 vs 5.521 GB`), **`16.5%` lower peak memory** (`6.763 vs 8.096 GB`), and **`1.19x–1.22x` faster steps** (`708.4–724.7 ms vs 862.6–863.1 ms`).
- **vs `stock_adamw_bf16_rtn`**: At `0.5B`, the tied `151,936`-vocab embedding + norms place **`136.2M / 494.0M` params (`27.6%`)** on the `12 B/p` FP32-protected island (`168` ZipSR tensors = `357.8M`, `72.4%`; `122` FP32-island tensors = `136.2M`, `27.6%`), so `zipsr_mlx` steady-state active memory (`2.800 GB`) sits close to `stock_adamw_bf16_rtn` (`2.761 GB`, `6 B/p` pure BF16 states without FP32 embedding master weights). During full-loop training, `zipsr_mlx` has **`+65.6%` higher peak** (`6.763 vs 4.084 GB`, driven by live BF16 gradients plus transient FP32 `w32/m32/v32/g32` temporaries on the `136.2M` embedding island) and **`+40.5%–43.7%` higher step latency** (`708.4–724.7 ms vs 504.3 ms`, from `290` per-leaf `mx.eval()` synchronizations per step).
- **Why stochastic rounding matters**: On a 100-step memorization micro-SFT at `2e-5–5e-5`, naive BF16-RTN converges (though showing a step-20 spike to `3.9393` at `lr=5e-5` where `zipsr_mlx_cautious` stays at `0.2187`). The BF16 round-to-nearest ULP dead zone primarily manifests during long-horizon pretraining and low-LR cosine annealing, where unbiased stochastic rounding matches FP32 (see [`arXiv:2612.32866`](https://arxiv.org/abs/2612.32866)).

### 3. Real `mlx-lm` `Qwen2.5-1.5B` 16 GB M4 Fit Proof (`v0.1.0` -> `v0.1.2`, Leak-Free, 20 steps, `seq_len=64`, `lr=2e-5`)

| Arm | Loss s1 | Loss s10 | Loss s20 | Active (GB) | Peak (GB) | Median ms/step | Mean ms/step | NaN/Inf |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `stock_adamw_bf16_rtn` (`v0.1.0`) | 4.3767 | 1.0206 | 2.4205 | 8.626 | 11.921 | 1404.4 | -- | 0 |
| `zipsr_mlx_nocautious` (`v0.1.0`) | 4.3767 | 1.7087 | 2.5561 | **6.784** | 14.876 | 8328.8 | -- | 0 |
| `zipsr_mlx_cautious` (`v0.1.0`) | 4.3767 | 1.3446 | **1.9092** | **6.784** | 14.876 | 7815.1 | -- | 0 |
| `zipsr_mlx_nocautious` (`v0.1.1`) | 4.3767 | 1.7173 | 2.5994 | **6.784** | **13.572** | 4278.8 | -- | 0 |
| `zipsr_mlx_cautious` (`v0.1.1`) | 4.3767 | 1.5681 | 2.0661 | **6.784** | **13.572** | 4052.8 | -- | 0 |
| `zipsr_mlx_nocautious` (`v0.1.2`, default) | 4.3767 | 1.6943 | 2.5803 | **6.785** | 13.573 | **2680.3** | 2922.1 | 0 |
| `zipsr_mlx_nocautious` (`v0.1.2`, `cache_limit=512MB`) | 4.3767 | 1.6989 | 2.5373 | **6.784** | **13.572** | **2438.2** | 2453.7 | 0 |
| `zipsr_mlx_cautious` (`v0.1.2`, default) | 4.3767 | 1.3527 | 2.0220 | **6.785** | 13.573 | **2399.5** | 2460.7 | 0 |
| `zipsr_mlx_cautious` (`v0.1.2`, `cache_limit=512MB`) | 4.3767 | 1.3499 | 2.0655 | **6.784** | **13.572** | **2433.7** | 2535.9 | 0 |

- **`v0.1.2` matched M4 improvement (island-last + hoisted `fparams` + 64t SIMD Kernel 3)**: Under the identical `Qwen2.5-1.5B` model, hyperparameters, and `0.000 GB` baseline, `v0.1.2` default arm cuts median step latency to **`2.40 s/step` (`cautious`, `1.69x` vs `v0.1.1` / `3.26x` vs `v0.1.0`, wall `48.96 s`)** and **`2.68 s/step` (`nocautious`, `1.60x` vs `v0.1.1` / `3.11x` vs `v0.1.0`, wall `57.08 s`)**; adding `mx.set_cache_limit(512 * 1024 * 1024)` (without capping `wired_limit`) reaches **`2.44 s/step` (`1.75x` vs `v0.1.1` / `3.42x` vs `v0.1.0`)** on `nocautious` and **`2.43 s/step` (`1.67x` vs `v0.1.1`)** on `cautious`. Setting `mx.set_wired_limit` to `0.75x` (`8.00 GiB`) or `1.0x` (`10.67 GiB`) `max_recommended_working_set_size` aborts with Metal `kIOGPUCommandBufferCallbackErrorOutOfMemory` because peak unified memory hits `13.57 GB` (`2.0004x` active, reached during Step 1 `opt.step_model` while the caller still holds `grads`). Step-1 loss matches bit-identically (`4.376694`) across `v0.1.0`, `v0.1.1`, and `v0.1.2` (`0` NaN/Inf).
- **`v0.1.1` baseline note (compiled FP32 island + native BF16 gradients)**: Relative to `v0.1.0`, `v0.1.1` kept steady-state active memory identical (`6.7844 GB`, **`21.4%` / `1.842 GB` below `stock_adamw_bf16_rtn`** `8.626 GB`) while cutting peak by **`-1.304 GB` (`-8.77%`, `14.8761 -> 13.5721 GB`)** and nearly doubling throughput (`1.93x–1.95x`).
- **Crossover vs `BF16-RTN` & honest 16 GB trade-off**: At `1.5B`, `196` 2D trunk tensors (`1,310,195,712` params, **`84.9%`**) run in 4-bit ZipSR state while `142` embedding/norm tensors (`233,518,592` params, **`15.1%`**) stay protected in FP32, whereas stock FP32 AdamW requires `~17.25 GB` (`12 B/p` weights + states) to `~23.00 GB` (`16 B/p` including FP32 grads) and cannot fit on a 16 GB machine. Even at `2.40–2.44 s/step`, `13.57 GB` peak unified memory (vs `11.921 GB` / `1.40 s/step` for `stock_adamw_bf16_rtn`) still sits close to macOS's 16 GB ceiling. All arms show higher single-batch loss at step 20 than step 10 because the single-sequence (`batch=1, seq_len=64`) strided window reaches an unseen tail segment of the passage at step 20.
- **Target hardware sweet spot**: A `16 GB` Mac mini M4 is our strictest stress and bit-exactness floor, not the throughput sweet spot for `1.5B+` full-parameter training (where `mlx-lm` QLoRA is faster on 16 GB). ZipSR-MLX targets **`64–512 GB` M3/M4 Max & Ultra** workstations running `7B–70B` full-parameter continual pretraining / RLVR, where the FP32 embedding island shrinks below `<5%` and peak unified memory stays comfortably below physical RAM.

## Live Metal 3.1 Bit-Exactness (`6/6` 0-bit SHA-256)

All six golden vectors below are pinned verbatim in [`tests/fixtures/golden_vectors.json`](tests/fixtures/golden_vectors.json) and verified `0`-bit identical between the NumPy CPU oracle and live Apple M4 Metal 3.1 execution (`36/36` CPU and `6/6` Metal tests pass on `v0.1.2`, macOS 15.3.2, Python 3.9.6, MLX 0.29.3 — including `0` FP32 ULP across all 4 `v5_bf16g`/`v5_f32g` step-2 combinations, bounded `cautious_max_scale` `{None, 4.0, 8.0}`, single-`NaN` / all-`NaN` / `-0.0f` grad / `-0.0f` weight `0x8000 -> 0x0000` / cold-block `wd==0` vs `wd>0`, and live 3D `(384, 256, 256)` MoE `SwitchLinear` + `(384, 512)` `.gate.` router checks):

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
