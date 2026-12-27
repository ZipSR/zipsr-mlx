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
> - **Where `zipsr-mlx` wins**: Compressing persistent trunk weight + optimizer state from **`12–16 B/p`** (FP32 AdamW) to **`3.0625 B/p`** (`ZipSRAdamW` / `ZipSRAdamWMLX`, **`1.03125 B/p`** optimizer state on `row_v_int8_m` embeddings!) or **`~3.01 B/p`** (`ZipSRMuon`) with unbiased BF16 stochastic rounding — **preventing macOS unified-memory OOM and SSD swap cliffs**. On a `16.0 GiB` Apple M4 running `Qwen2.5-1.5B` (`seq_len=64`, `mlx 0.33.0`), compiled `ZipSRAdamWMLX(emb_state_mode="row_v_int8_m")` reaches **`4.401 GiB` steady active / `896.87 ms/step`** vs stock `bf16_rtn` **`8.626 GiB` active / `13.431 GiB` peak / `8,237.09 ms/step`** (`9.18x` faster by eliminating swap thrashing), and runs **`seq_len=512` + `grad_checkpoint`** at **`9.205 GiB` peak** (`0` OOM, `0` drift).
> - **Pure C++26 Zero-CoW `Primitive` (`zipsr-mlx-build-ext`)**: With the optional C++26 Metal extension built on macOS (`Python >= 3.10`, `mlx >= 0.30.1`), `zipsr-mlx-bench --backend cpp_ext` runs isolated `1.5b` trunk updates in **`158.96 ms` (`72.60 GB/s`, `1.000x` peak/active)** vs **`364.94 ms` (`31.62 GB/s`, `1.061x`)** on the legacy Python `metal_py` fallback — **`2.30x` faster** with **`100.0%`** zero-copy tensor donation and **`196/196` `0`-bit SHA-256** parity against the CPU oracle.
> - **Path A vs Path B Metal compile note**: All local Apple M4 measurements below use **Xcode-free Path B runtime Metal compilation** (`MTLMathModeSafe` + `MTLMathFloatingPointFunctionsPrecise`, `#pragma STDC FP_CONTRACT OFF`). Precompiled **Path A `.metallib`** is locally **`not_checked`** on CLT-only macOS without Xcode (configured via optional CI workflow on `macos-15`).
> - **`ZipSRMuon` MoE routing boundary**: `ZipSRMuon` handles 2D trunk projections natively via C++26 `Kernel 2` / `Kernel 4` and automatically routes **3D MoE `SwitchLinear` expert tensors** to `aux_optimizer` (`ZipSRAdamW`).

# ZipSR-MLX

Masterless **BF16 + stochastic rounding** and **4-bit block-128 NF4/Dyn4 AdamW** (**`3.0625 B/p`** persistent 2D/3D/4D trunk footprint; **`8.125 B/p`** per-step kernel traffic with native BF16 gradients, `10.125 B/p` with FP32 gradients), opt-in **`row_v_int8_m`** dense embedding compression (**`1.03125 B/p`** optimizer state on `vocab >= 32000`), and **FTZ-safe INT8-RTN + UE8M0 `ZipSRMuon`** (`Polar Express`, `NorMuon`, fused `SG-1` CWD Metal 3.1 `Kernel 4`) for **Apple Silicon MLX** (`>=0.30.1`, Python `>=3.10`).

> Companion repositories: [`a2o-labs/zipsr-adamw`](https://github.com/a2o-labs/zipsr-adamw) (CUDA / ROCm Triton), [`a2o-labs/zipsr-silicon`](https://github.com/a2o-labs/zipsr-silicon) (ASIC / RTL), and [`arXiv:2612.32866`](https://arxiv.org/abs/2612.32866). Licensed under Apache-2.0.

<p align="center">
  <img alt="ZipSR-MLX Apple M4 16 GB Scaling Overview" src="https://raw.githubusercontent.com/a2o-labs/zipsr-mlx/main/assets/hero-mechanism.svg" width="840">
</p>

*Codebase footprint (version locked at `0.1.4` pending release cut): `6,420` physical Python LOC (`5,394` non-blank/non-comment) across `24` core files in `src/zipsr_mlx/{__init__.py,core,kernels,optim}`, `339` CLI LOC (`2` files), `2,062` C++26 Primitive LOC (`15` `.cpp`/`.hpp` files under `src/zipsr_mlx/kernels/cpp_primitive/`), and `1,341` Metal 3.1 LOC in `src/zipsr_mlx/kernels/zipsr_metal.metal`.*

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
- **Cross-backend `Smooth-Knee` `Polar Express`**: `ZipSRMuon` preserves `"nanochat_prebaked_1p02"` default and recommends explicit `polar_express_variant="smooth_knee_8bit_1p02"` for `INT8-UE8M0` runs (`30/30` IEEE-754 `float64` bit-identical with `zipsr-adamw`). `3D` MoE `SwitchLinear` experts route automatically to `aux_optimizer`.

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

- **Empirical `Kernel 3v` A/B sweep (`1.5b` on M4)**: `TG=256` dynamic `219.07 ms` single / `212.22 ms` batch -> `TG=128` `217.45 / 211.73 ms` -> `TG=32` `215.29 / 209.95 ms` -> `constant`-cached `TG=32` `187.09 / 184.93 ms` -> **winning `[[max_total_threads_per_threadgroup(32)]]` + `constant` + `philox4x32_7_unrolled` + hoisted `m_nf4_sr` + disjoint `K=16` `ConcurrentContext`: `164.55 ms` single / `158.91 ms` batch (`72.62 GB/s`)**.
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

## Verification Suite (`98/98` CPU + Z3, `20/20` Metal, `0` Skipped)

```bash
ruff format --check src tests scripts
ruff check src tests scripts
python3 -B scripts/a2o_checkpatch.py --strict   # total=0 (A2O-E01..E09)
python3 -B tests/cpu/contracts/test_no_tautological_mocks.py --plant-fault
pytest tests/cpu/ -v -rs                        # 98/98 passed (incl. Z3, 0 skipped)
pytest tests/metal/ -v -rs                      # 20/20 passed in 0.60s (0 warnings, 0 skipped)
```

All golden SHA-256 vectors (`philox4x32_7`, `bf16_sr_special`, `muon_int8_ue8m0_edges`, `adamw_block128_nf4_dyn4`, `muon_step1_3x200`, `muon_step2_3x200`, `emb_rowv_golden`) remain **`0`-bit identical** between CPU oracle and live Apple M4 Metal 3.1 execution.

## Community Leaderboard (64 / 128 / 256 / 512 GB Macs Wanted)

```bash
zipsr-mlx-bench --backend cpp_ext --scales 500m,1.5b,moe-switch --cache-limit-mb 512 --emit-leaderboard-row
zipsr-mlx-bench --backend cpp_ext --emb-state-mode row_v_int8_m --scales 1.5b-emb --cache-limit-mb 512 --emit-leaderboard-row
```

Submit verified rows to [`docs/LEADERBOARD.md`](docs/LEADERBOARD.md) via our [Benchmark Submission issue form](https://github.com/a2o-labs/zipsr-mlx/issues/new?template=benchmark_submission.yml).
