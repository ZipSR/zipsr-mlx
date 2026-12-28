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

Masterless **BF16 + stochastic rounding** and **4-bit block-128 NF4/Dyn4 AdamW** (**`3.0625 B/p`** persistent 2D/3D/4D trunk footprint; **`8.125 B/p`** per-step kernel traffic with native BF16 gradients, `10.125 B/p` with FP32 gradients), opt-in **`row_v_int8_m`** dense embedding compression (**`1.03125 B/p`** optimizer state on `vocab >= 32000`), and **FTZ-safe INT8-RTN + UE8M0 `ZipSRMuon`** (`Polar Express`, `NorMuon`, fused `SG-1` CWD Metal 3.1 `Kernel 4`) for **Apple Silicon MLX** (`>=0.30.1`, Python `>=3.10`).

> Companion repositories: [`a2o-labs/zipsr-adamw`](https://github.com/a2o-labs/zipsr-adamw) (CUDA / ROCm Triton), [`a2o-labs/zipsr-silicon`](https://github.com/a2o-labs/zipsr-silicon) (ASIC / RTL), and [`arXiv:2612.32866`](https://arxiv.org/abs/2612.32866). Licensed under Apache-2.0.

<p align="center">
  <img alt="ZipSR-MLX Apple M4 16 GB Scaling Overview" src="https://raw.githubusercontent.com/a2o-labs/zipsr-mlx/main/assets/hero-mechanism.svg" width="840">
</p>

*Codebase footprint (v0.2.3): `10,562` physical Python LOC (`8,837` non-blank/non-comment) across `40` core files in `src/zipsr_mlx/{__init__.py,core,kernels,optim}`, `712` CLI LOC (`4` files), `3,497` C++26 Primitive LOC (`21` `.cpp`/`.hpp` files under `src/zipsr_mlx/kernels/cpp_primitive/`), and `2,687` Metal 3.1 LOC across `zipsr_metal.metal` (`847`), `zipsr_metal_emb.metal` (`837`), `zipsr_metal_ext.metal` (`418`), and `zipsr_metal_muon_wb.metal` (`585`).*

## Installation

Install directly from [PyPI](https://pypi.org/project/zipsr-mlx/) (requires **Python `>=3.10`**; installs `mlx>=0.30.1` automatically on Apple Silicon macOS):

```bash
pip install zipsr-mlx
# Optional C++26 zero-CoW Primitive build dependencies (macOS arm64):
pip install "zipsr-mlx[cpp]"
zipsr-mlx-build-ext

# Optional mlx-lm support:
pip install "zipsr-mlx[lm]"
```

**Prebuilt macOS `arm64` Wheels (CMake-Free, GitHub Releases Only)**: PyPI publishes strictly the pure `py3-none-any` wheel to prevent MLX C++ ABI drift. Prebuilt Path B `macosx_15_0_arm64` wheels (`cp310`–`cp313` × `mlx 0.31`–`0.32` and `cp311`–`cp313` × `mlx 0.33`; C++26 extension requires `mlx >= 0.31`, while the pure-Python `metal_py` fallback supports `mlx >= 0.30.1`) are attached **only** to GitHub Releases and protected at import time by the `PyInit` exact MLX version guard:

```bash
# Replace <ver>, <mm> (e.g. 33 for mlx 0.33.x), and <py> (e.g. cp312) to match your environment:
pip install "https://github.com/a2o-labs/zipsr-mlx/releases/download/v<ver>/zipsr_mlx-<ver>-0mlx<mm>-<py>-<py>-macosx_15_0_arm64.whl"
```

On Linux/x86_64, `zipsr-mlx` installs cleanly with zero `mlx` or PyTorch dependency so you can run the NumPy CPU oracle, Z3 formal donation proofs, static Metal hygiene checks, and multi-architecture routing contracts in CI.

## Quickstart (`ZipSRAdamWMLX` + `mx.compile` + `row_v_int8_m`)

```python
import functools
import mlx.core as mx
import mlx.nn as nn
from zipsr_mlx import ZipSRAdamWMLX

mx.set_cache_limit(512 * 1024 * 1024)

opt = ZipSRAdamWMLX(
    learning_rate=2e-5,  # float or pure-mx callable(step) -> array
    betas=(0.9, 0.999),
    eps=1e-8,
    weight_decay=0.01,
    use_cautious=True,
    emb_state_mode="row_v_int8_m",  # compresses vocab >= 32000 embeddings
    use_cpp_extension=True,
    use_batch_primitive=True,  # K=16 chunked zero-CoW batch dispatch
)
opt.init(model.trainable_parameters())
state = [model.state, opt.state]

@functools.partial(mx.compile, inputs=state, outputs=state)
def train_step(batch):
    loss, grads = nn.value_and_grad(model, loss_fn)(model, batch)
    opt.update(model, grads)
    return loss
```

- **Custom-loop legacy optimizer (`ZipSRAdamW`)**: remains available with `eval_chunk_size=8` and `consume_grads=True` for loops outside `mx.compile`, plus `save_optimizer_safetensors` / `load_optimizer_safetensors` aligned `16 KiB` mmap checkpoints (Schema v1/v2, zero `pickle`).
- **Multi-architecture routing protections (`core/arch_tokens.py`)**: exact-segment matching protects PLE/N-gram/vision position embeddings (`_EMB_ROWV_DENY_SEGMENTS`), SSM/GDN/Mamba/HC/DSA parameters, MoE routers, norms, biases, and final output heads; `emb_rowv_min_vocab` defaults to **`32000`** (covering `Llama-2`/`TinyLlama`/`Mistral` `32k` as well as `Qwen` `151,936`).
- **Cross-backend `Smooth-Knee` `Polar Express`, 3D MoE `O(1)` Lazy Decay & `plan_memory()` (`v0.2.3`)**: `ZipSRMuon` preserves `"nanochat_prebaked_1p02"` default, recommends explicit `polar_express_variant="smooth_knee_8bit_1p02"` for `INT8-UE8M0` runs (`30/30` IEEE-754 `float64` bit-identical with `zipsr-adamw`), and supports 4-step `Smooth-Knee` (`0.207635 <= 0.25` worst ortho error on `512x256`). 3D MoE `SwitchLinear` experts support adaptive microbatch `expert_chunk_size="auto"` plus opt-in `step_model(..., lazy_experts=True)` + `flush_lazy_experts()` (zero `.item()` sync, `float64` prefix log-WD, `W_sat=405`, auto-flushed on `lazy_experts=True -> False` and `state_dict()`, `double_flush` `1 -> 0` `0-bit` idempotent, `inactive_wd_err = 0.00166 <= 0.002` vs analytic `0.995508`; `10/10` Path B primitives strictly donate at `1.0x`, `extra_live_bytes = 0`). Static zero-`mlx` memory planner `plan_memory()` / `MemoryPlan` (`16,384` B page aligned) is exposed via `zipsr-mlx-bench --plan-memory` (`PUBLIC_ABI.json` `17` exports). On Apple M3+ (`arch_gen >= 15`), L2-gated `direct_l1` `zipsr_bf16_syrk` (`2.00 KiB` TG, `-81.4%`, `0` K-loop barriers) wins `18/18` aligned shapes `<= 4096` by `+5.63%` to `+26.78%` (median **`+16.3%`**), falling back to `8.75 KiB` `union` scratch (`-18.6%`) otherwise (`backend_info()` exposes `metal_architecture_gen`).
- **Sparse Mode B `lazy_row_v_int8_m` & Compiled Trainers**: `emb_state_mode="lazy_row_v_int8_m"` enables race-free sparse embedding updates (`tie=True` fail-closed; `8/8` stateful C++26 primitives strictly pointer-donated `1.0x`, `lazy_flush` `5/5`). `opt.make_compiled_trainer(model, loss_fn, ..., split_stages="auto")` is the default compiled trainer (fuses into a single graph when unclipped, switches to two-stage `P1a` when `max_grad_norm` or `grad_scale` is set, and aligns `0`-based LR scheduling with eager `apply_gradients`). For tight unified memory or long sequences without `grad_checkpoint`, explicit opt-in `opt.make_layerwise_compiled_trainer(model, experimental_p1b=True)` is available.

### M4 Unified Memory Three-Regime Selection Guide (`Qwen2.5-1.5B`, `V=151,936`, `row_v_int8_m`, `swap_delta_mb=0.0`)

Two-stage splitting (`split_stages=True`) never beats single-graph fusion when `max_grad_norm=None` and `grad_scale=None` because Stage-1 must retain the full gradient tree before Stage-2 runs. Choose by regime:

| Regime | Workload | Recommended API | Active (GiB) | Peak (GiB) | Median ms/step | Notes |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| **A** | Unclipped (`max_grad_norm=None`) | `make_compiled_trainer(..., split_stages="auto")` (fuses single graph) | 4.401 | **6.4794** | **406.579** | Exact `6,957,198,320 B` parity with manual `single_graph` (`405.928 ms`); explicit `split_stages=True` noclip is `7.8011 GiB / 437.912 ms` |
| **B** | Global L2 clipping (`max_grad_norm=1.0`) | `make_compiled_trainer(..., max_grad_norm=1.0)` (two-stage `P1a`) | 4.401 | **8.6429** (`seq=64`) / **9.2294** (`seq=512, gc`) | **690.181** (`seq=64`) / **2,193.328** (`seq=512, gc`) | Releases fwd activations before opt step: vs `v0.2.0` single-graph `clip=1.0` (`11.415 GiB / 896.87 ms` at `seq=64`, `9.205 GiB / 2,728.04 ms` at `seq=512`) |
| **C** | Tight 16 GiB RAM or `seq=512` without `grad_ckpt` (unclipped, untied) | `make_layerwise_compiled_trainer(..., experimental_p1b=True)` (opt-in `P1b`) | 4.401 | **5.3687** (`seq=64`) / **5.3765** (`seq=512`) | 599.348 (`seq=64`) / 2,799.258 (`seq=512`) | Saves **`-1.1107 GiB`** vs Regime A (`+47.6%` latency) at `seq=64` and **`-3.8529 GiB`** vs Regime B `gc` (`+27.6%` latency) at `seq=512` |

## Verified Apple M4 (16.0 GiB) Benchmarks (`mlx 0.33.0`, Path B `safe+precise`, `wired_limit_modified=false`)

All results below were measured live on an **Apple Mac mini M4 (16.0 GiB, `applegpu_g16g`)** running **macOS 15.3.2**, **Python 3.12.13**, **MLX 0.33.0**, **AppleClang 17.0.0 (`-std=c++26`)**, `cache_limit=512 MiB`, and unmodified `wired_limit` (`wired_limit_modified=false`).

### 1. Isolated Optimizer Micro-Bench (`zipsr-mlx-bench --backend cpp_ext --cache-limit-mb 512`)

> **Scope note**: Measures **isolated optimizer steps only** (no forward/backward activations). See Section 2 for full-loop offline `mlx-lm` end-to-end training numbers.

| Scale | Backend | Params | Active (GiB) | Peak (GiB) | Peak / Active | Median (ms) | p95 (ms) | Eff. GB/s |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `500m` | `cpp_ext` (`K=16` batch) | 503.3M | 2.373 | 2.373 | **1.000x** | **61.51** | 62.57 | **66.49** |
| `1.5b` | `cpp_ext` (`K=16` batch) | 1420.3M | 6.700 | 6.700 | **1.000x** | **158.96** | 159.98 | **72.60** |
| `1.5b` | `cpp_ext` (single-leaf) | 1420.3M | 6.700 | 6.700 | **1.000x** | 164.55 | 167.24 | 70.13 |
| `1.5b` | `metal_py` (legacy fallback) | 1420.3M | 6.700 | 7.108 | 1.061x | 364.94 | 373.96 | 31.62 |
| `moe-switch` | `cpp_ext` (`K=16` batch) | 839.4M | 3.965 | 3.972 | **1.002x** | **97.47** | 98.82 | **69.97** |
| `1.5b-emb` | `cpp_ext` (`row_v_int8_m`) | 1653.7M | 7.794 | 7.794 | **1.000x** | **186.09** | 186.80 | **72.20** |

- **Empirical `Kernel 3v` A/B sweep (`1.5b` on M4)**: `TG=256` dynamic `219.07 ms` single / `212.22 ms` batch -> `TG=128` `217.45 / 211.73 ms` -> `TG=32` `215.29 / 209.95 ms` -> `constant`-cached `TG=32` `187.09 / 184.93 ms` -> **winning `[[max_total_threads_per_threadgroup(32)]]` + `constant` + `philox4x32_7_unrolled` + hoisted `m_nf4_sr` + disjoint `K=16` `ConcurrentContext`: `164.55 ms` single / `158.91 ms` batch (`72.62 GB/s`)**. In `v0.2.2`, `Kernel 3v` aligned `ushort` `mq/vq` coalescing passes `4/4` `0-bit` CPU oracle checks and sustains **`159.2 ms / 72.49 GB/s`** (`1.0x` peak/active, `swap_delta_mb=0.0`, anchored to Base M4's `~75–78 GB/s` `1:1` R/W roof).
- **Zero-copy donation & `ZipSRMuon`**: `10/10` (**`100.0%`**) zero-copy tensor donation (`d_peak = 378 B` metadata scalars only, `peak/active = 1.000018`). `ZipSRMuon(use_cpp_extension=True)` on `16x1536x1536` runs in **`535.01 ms`** (`0.1763 / 0.2510 GiB`, `peak/active = 1.4238`).

### 2. Hard-Offline Multi-Architecture E2E (`scripts/bench_e2e_offline.py`)

Each arm runs in an **isolated subprocess** starting from **`0` active bytes** with `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `socket.socket.connect` blocked (`OFFLINE_VERIFICATION_NO_NETWORK`). Common schedule: pure-`mx` `base_lr = 2e-5`, `4`-step warmup (`0.1*lr -> lr`) + cosine decay to `0.1*lr`, `grad_clip_norm = 1.0`, `betas=(0.9, 0.999)`, `wd=0.01`, `seed=42`.

| Model | Arm | `seq_len` / Steps | Ext | Active (GiB) | Peak (GiB) | Median ms/step | Loss s1 -> end | Drift (`s10-s3`) |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | :--- | ---: |
| `Qwen2.5-1.5B` | **A**: `stock_adamw_bf16_rtn` | 64 / 20 | `False` | 8.626 | 13.431 | 8,237.09 | 4.5769 -> 2.9353 | -477.8 MB |
| `Qwen2.5-1.5B` | **B**: `ZipSRAdamW` (`metal_py`, `consume_grads`) | 64 / 20 | `False` | 6.784 | 11.589 | 1,500.09 | 4.5769 -> 2.4138 | **0 B** |
| `Qwen2.5-1.5B` | **C**: `ZipSRAdamWMLX` (`fp32_emb`) | 64 / 20 | **`True`** | 6.784 | 11.589 | **1,221.89** | 4.5769 -> 2.4757 | **0 B** |
| `Qwen2.5-1.5B` | **D**: `ZipSRAdamWMLX` (`row_v_int8_m`, `mx.compile`) | 64 / 20 | **`True`** | **4.401** | 11.415 | **896.87** | 4.5769 -> 2.4194 | **0 B** |
| `Qwen2.5-1.5B` | **E**: `ZipSRAdamWMLX` (`row_v_int8_m`, `grad_ckpt`) | 512 / 10 | **`True`** | **4.401** | **9.205** | 2,728.04 | 1.6291 -> 0.0220 | **0 B** |
| `TinyLlama-1.1B` | `fp32_emb` (`vocab=32k`, `tie=False`) | 64 / 10 | **`True`** | 4.474 | 7.594 | 793.82 | -- | -- |
| `TinyLlama-1.1B` | `row_v_int8_m` (`emb_rowv_tensors=2`) | 64 / 10 | **`True`** | **3.135** | **6.255** | **760.55** | 4.2867 -> 3.1842 | **0 B** |
| `Qwen2.5-0.5B` | `fp32_emb` (`vocab=151k`, `tie=True`) | 64 / 10 | **`True`** | 2.800 | 5.045 | 427.60 | -- | -- |
| `Qwen2.5-0.5B` | `row_v_int8_m` (`emb_rowv_tensors=1`) | 64 / 10 | **`True`** | **1.410** | **3.655** | **389.12** | 4.8436 -> 3.3489 | **0 B** |

- **Embedding savings**: `Arm C - Arm D` steady active drops **`2.3834 GiB`** (**`2.5592 GB` decimal**, `2,559,180,652 B`); `TinyLlama-1.1B` peak drops **`-1.3388 GiB`** (`emb_rowv_tensors=2`); `Qwen2.5-0.5B` peak drops **`-1.3901 GiB`** (`emb_rowv_tensors=1`).
- **Honest Arm C vs Arm B loss note**: `loss_step20` differs by `2.57%` (`2.475701` vs `2.413772`) because Apple's `mx.fast.metal_kernel` API (`metal_py`) exposes `math_mode="safe"` without `MTLMathFloatingPointFunctionsPrecise` (only the C++26 Path B extension sets both!). Under the unique-token `[1, 65]` 0-bit check, C++26 `ZipSRAdamWMLX` matches the NumPy CPU oracle **`196/196` trunk leaves (`100.0%`, `0` mismatches)** plus **`embed_tokens` `1/1`**, while legacy `metal_py` matched `146/196`.

### 3. Apple M3+ Dynamic Caching `zipsr_bf16_syrk` 3-Arm M4 Ablation (`metal_architecture_gen = 16`)

Independent hardware-mechanism verification inspired by the public M3+ Dynamic Caching discussion in [`ml-explore/mlx#5298`](https://github.com/ml-explore/mlx/issues/5298) (and `@zcbenz`'s public technical notes) — not an official Apple endorsement. Single SIMD-32 `Kernel 3v` already uses **`0 B`** `threadgroup` memory; this ablation targets `zipsr_bf16_syrk` scratch sizing.

| Arm | Kernel / Scratch Layout | Threadgroup Bytes | vs Arm 0 TG | K-loop Barriers | L2-Resident Aligned (`<= 4096`, `18` shapes) | L2 Cliff (`k >= 8192`) | Parity |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- | :--- |
| **Arm 0** | Baseline separate tiles | `10.75 KiB` (`11,008 B`) | baseline | baseline | baseline | baseline | `0-bit` sym |
| **Arm 1** | Universal `union` scratch | `8.75 KiB` (`8,960 B`) | **`-18.6%`** | unchanged | median `-0.56%` (fallback path) | **safe fallback** | `0-bit` exact |
| **Arm 2** | Gated `direct_l1` (`arch_gen >= 15`) | **`2.00 KiB` (`2,048 B`)** | **`-81.4%`** | **`0`** | **`18/18` wins (`+5.63% .. +26.78%`, med `+16.3%`)** | cliff: `-10.78%`, `-36.84%`, `-46.29%` (auto-fallback to Arm 1) | `0-bit` exact |

### 4. `v0.2.3` 3D MoE `O(1)` Lazy Decay & `plan_memory()` 4-Scale M4 Calibration

| 3D MoE Case (`8` cosine steps, `beta=0.95`, `wd=0.05`) | Peak / Active | Pre-flush Sleep `0-bit` | `wd_err` vs Analytic (`0.995508`) | `double_flush` | `lazy` / `eager` ms/step | Speedup |
| :--- | ---: | :---: | ---: | :--- | ---: | ---: |
| `[8, 512, 512]` (`auto`) | **`1.4493x`** (`<= 1.50`) | `true` | **`0.00166`** (`<= 0.002`) | `1 -> 0` (`0-bit`) | `33.93` / `41.341` | **`1.218x`** |
| `[64, 512, 512]` (`k_cur=8 < E`) | **`1.327x`** (`<= 1.50`) | `true` | **`0.00166`** (`<= 0.002`) | `1 -> 0` (`0-bit`) | `109.337` / `111.531` | **`1.02x`** |

*Honest BF16-SR drift note (`inactive_wd_only`): `eager` applies `8` consecutive Philox-7 BF16-SR roundings (`max_err = 0.011426`, `mean_err = 0.001473` vs analytic; `|lazy - eager| = 0.011719`), whereas `lazy` applies exact `float64` prefix `D_wd(0, 8)` with a single rounding on flush (`0.00166`).*

| Preset (`plan_memory()`, `16,384` B page) | `emb_state_mode` | `persistent_bytes_exact` | Actual Persist (B) | Persist Err | `peak_bytes_estimated` | Actual Peak (B) | Peak Err | Underest. |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `500m` | `fp32` | `1,541,406,720` | `1,541,413,844` | **`-0.0005%`** | `2,594,652,160` | `2,548,047,178` | **`+1.829%`** | `false` |
| `1.5b` | `fp32` | `4,353,556,480` | `4,353,563,268` | **`-0.0002%`** | `7,310,458,880` | `7,194,156,026` | **`+1.6166%`** | `false` |
| `1.5b-emb` | `row_v_int8_m` | `5,061,607,424` | `5,061,614,212` | **`-0.0001%`** | `8,502,870,016` | `8,368,954,494` | **`+1.6001%`** | `false` |
| `moe-switch` | `fp32` | `2,576,351,232` | `2,576,354,660` | **`-0.0001%`** | `4,327,342,080` | `4,267,707,893` | **`+1.3973%`** | `false` |

## Verification Suite (`127/127` CPU + Z3, `43/43` Metal, `0` Skipped)

```bash
ruff format --check src tests scripts
ruff check src tests scripts
python3 -B scripts/a2o_checkpatch.py --strict   # total=0 (A2O-E01..E09)
python3 -B tests/cpu/contracts/test_no_tautological_mocks.py --plant-fault
pytest tests/cpu/ -v -rs                        # 127/127 passed (incl. Z3, 0 skipped)
pytest tests/metal/ -v -rs                      # 43/43 passed (0 warnings, 0 skipped)
```

All golden SHA-256 vectors (`philox4x32_7`, `bf16_sr_special`, `muon_int8_ue8m0_edges`, `adamw_block128_nf4_dyn4`, `muon_step1_3x200`, `muon_step2_3x200`, `emb_rowv_golden`) remain **`0`-bit identical** between CPU oracle and live Apple M4 Metal 3.1 execution.

## Community Leaderboard (64 / 128 / 256 / 512 GB Macs Wanted)

```bash
zipsr-mlx-bench --backend cpp_ext --scales 500m,1.5b,moe-switch --cache-limit-mb 512 --emit-leaderboard-row
zipsr-mlx-bench --backend cpp_ext --emb-state-mode row_v_int8_m --scales 1.5b-emb --cache-limit-mb 512 --emit-leaderboard-row
```

Submit verified rows to [`docs/LEADERBOARD.md`](docs/LEADERBOARD.md) via our [Benchmark Submission issue form](https://github.com/a2o-labs/zipsr-mlx/issues/new?template=benchmark_submission.yml).
