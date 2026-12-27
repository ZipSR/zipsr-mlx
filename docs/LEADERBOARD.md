# Apple Silicon Community Benchmark Leaderboard

`zipsr-mlx` verifies masterless 4-bit AdamW scaling (**`3.0625 B/p`** persistent 2D trunk footprint; **`8.125 B/p`** per-step kernel traffic with native BF16 gradients) across Apple Silicon unified-memory tiers.
Submissions from **64 GB, 128 GB, 192 GB, 256 GB, and 512 GB** Macs are welcome!

> **IMPORTANT — Isolated Trunk Micro-Benchmark vs End-to-End `mlx-lm` Full-Loop Training**:
> `zipsr-mlx-bench` measures **isolated optimizer steps only** (no forward/backward activation graphs). Full-loop offline `mlx-lm` training peaks and step latencies are summarized separately below.

## How to Submit a Verified Row

1. Install `zipsr-mlx` on macOS (Apple Silicon, Python `>=3.10`, MLX `>=0.30.1`) and build the optional C++26 zero-CoW extension:

   ```bash
   pip install "zipsr-mlx[cpp]"
   zipsr-mlx-build-ext
   zipsr-mlx-bench --backend cpp_ext --scales 500m,1.5b,moe-switch --cache-limit-mb 512 --emit-leaderboard-row
   zipsr-mlx-bench --backend cpp_ext --emb-state-mode row_v_int8_m --scales 1.5b-emb --cache-limit-mb 512 --emit-leaderboard-row
   # Add 7b, 14b, or 32b on >=32 GB / 64 GB / 128 GB unified-memory Macs
   ```

2. Open a [Benchmark Submission issue](https://github.com/a2o-labs/zipsr-mlx/issues/new?template=benchmark_submission.yml) with the emitted Markdown row and JSON output.

## Verified Apple M4 (16.0 GiB) — C++26 Zero-CoW Extension (`mlx 0.33.0`, Path B `safe+precise`, `wired_limit_modified=false`)

Measured on an **Apple Mac mini M4 (16.0 GiB, `applegpu_g16g`)** (`macOS 15.3.2`, `Python 3.12.13`, `MLX 0.33.0`, `AppleClang 17.0.0 -std=c++26`, `--cache-limit-mb 512`). Path A `.metallib` is locally `not_checked` (CLT-only macOS without Xcode).

| Hardware (RAM) | Scale | Backend | Params | Active (GiB) | Peak (GiB) | Cache (GiB) | Peak / Active | Median Step (ms) | p95 (ms) | Eff. GB/s |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Apple M4` (16.0 GiB) | `500m` | `cpp_ext` (`K=16`) | 503.3M | 2.373 | 2.373 | 0.391 | **1.000x** | **61.51** | 62.57 | **66.49** |
| `Apple M4` (16.0 GiB) | `1.5b` | `cpp_ext` (`K=16`) | 1420.3M | 6.700 | 6.700 | 0.480 | **1.000x** | **158.96** | 159.98 | **72.60** |
| `Apple M4` (16.0 GiB) | `1.5b` | `metal_py` (legacy) | 1420.3M | 6.700 | 7.108 | 0.486 | 1.061x | 364.94 | 373.96 | 31.62 |
| `Apple M4` (16.0 GiB) | `moe-switch` | `cpp_ext` (`K=16`) | 839.4M | 3.965 | 3.972 | 0.399 | **1.002x** | **97.47** | 98.82 | **69.97** |
| `Apple M4` (16.0 GiB) | `1.5b-emb` | `cpp_ext` (`row_v_int8_m`) | 1653.7M | 7.794 | 7.794 | 0.480 | **1.000x** | **186.09** | 186.80 | **72.20** |

## Hard-Offline Multi-Architecture E2E Summary (`scripts/bench_e2e_offline.py`, Apple M4 16.0 GiB)

| Model | Arm | `seq_len` / Steps | Active (GiB) | Peak (GiB) | Median ms/step | Drift (`s10-s3`) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `Qwen2.5-1.5B` | `stock_adamw_bf16_rtn` | 64 / 20 | 8.626 | 13.431 | 8,237.09 | -477.8 MB |
| `Qwen2.5-1.5B` | `ZipSRAdamW` (`metal_py`) | 64 / 20 | 6.784 | 11.589 | 1,500.09 | **0 B** |
| `Qwen2.5-1.5B` | `ZipSRAdamWMLX` (`fp32_emb`) | 64 / 20 | 6.784 | 11.589 | 1,221.89 | **0 B** |
| `Qwen2.5-1.5B` | `ZipSRAdamWMLX` (`row_v_int8_m`, `mx.compile`) | 64 / 20 | **4.401** | 11.415 | **896.87** | **0 B** |
| `Qwen2.5-1.5B` | `ZipSRAdamWMLX` (`row_v_int8_m`, `grad_ckpt`) | 512 / 10 | **4.401** | **9.205** | 2,728.04 | **0 B** |
| `TinyLlama-1.1B` | `row_v_int8_m` (`emb_rowv_tensors=2`) | 64 / 10 | **3.135** | **6.255** | **760.55** | **0 B** |
| `Qwen2.5-0.5B` | `row_v_int8_m` (`emb_rowv_tensors=1`) | 64 / 10 | **1.410** | **3.655** | **389.12** | **0 B** |

## Open Community Slots

| Target Tier | Example Chips | Suggested `--scales` | Status |
| :--- | :--- | :--- | :--- |
| 64 GB | M4 Pro / M4 Max | `1.5b,7b` | Open — submit via [issue form](https://github.com/a2o-labs/zipsr-mlx/issues/new?template=benchmark_submission.yml) |
| 128 GB | M3 Max / M4 Max | `7b,14b` | Open — submit via [issue form](https://github.com/a2o-labs/zipsr-mlx/issues/new?template=benchmark_submission.yml) |
| 192 GB | M2 Ultra | `14b,32b` | Open — submit via [issue form](https://github.com/a2o-labs/zipsr-mlx/issues/new?template=benchmark_submission.yml) |
| 256 GB | M3 Ultra | `32b` | Open — submit via [issue form](https://github.com/a2o-labs/zipsr-mlx/issues/new?template=benchmark_submission.yml) |
| 512 GB | M3 Ultra | `32b` (plus `mlx-lm` 70B+) | Open — submit via [issue form](https://github.com/a2o-labs/zipsr-mlx/issues/new?template=benchmark_submission.yml) |
