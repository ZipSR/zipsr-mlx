# Apple Silicon Community Benchmark Leaderboard

`zipsr-mlx` verifies masterless 4-bit AdamW scaling (**`3.0625 B/p`** persistent 2D trunk footprint; **`8.125 B/p`** per-step kernel traffic with native BF16 gradients) across Apple Silicon unified-memory tiers.
Submissions from **64 GB, 128 GB, 192 GB, 256 GB, and 512 GB** Macs are welcome!

> **IMPORTANT — Isolated 2D Trunk Micro-Benchmark vs End-to-End `mlx-lm` Full-Loop Training**:
> `zipsr-mlx-bench` measures **isolated 2D transformer-trunk optimizer steps only** (no `233.5M`-param FP32 embedding island and no forward/backward activation graphs). End-to-end `mlx-lm` full-parameter training peaks and step latencies are higher than these micro-benchmark rows (for example, on `16 GB` M4 `Qwen2.5-1.5B` `seq_len=64`, `v0.1.3` full-loop reaches `10.262 GiB` peak / `1055–1094 ms/step` with `consume_grads=True` and `cache_limit=512 MiB`, vs `6.884 GiB` / `397.09 ms` in the isolated `1.5b` trunk sweep below). See [`README.md`](../README.md) Sections 2–3 for real end-to-end `mlx-lm` comparisons.

## How to Submit a Verified Row

1. Install `zipsr-mlx` from PyPI, a GitHub Release wheel, or source checkout on macOS (Apple Silicon, MLX `>=0.29`, Python `>=3.9`):

   ```bash
   pip install zipsr-mlx
   zipsr-mlx-bench --cpu-selftest --scales 124m,500m,1.5b --cache-limit-mb 512 --emit-leaderboard-row
   # Add 7b, 14b, or 32b on >=32 GB / 64 GB / 128 GB unified-memory Macs
   ```

2. Open a [Benchmark Submission issue](https://github.com/a2o-labs/zipsr-mlx/issues/new?template=benchmark_submission.yml) with the emitted Markdown row and JSON output.

## Verified Baseline — `zipsr-mlx-bench` CLI (`v0.1.3`, `--cache-limit-mb 512`)

Measured on an **Apple Mac mini M4 (16.0 GiB)** (`macOS 15.3.2`, `Python 3.9.6`, `MLX 0.29.3`, `wired_limit` unmodified) with `zipsr-mlx-bench --cpu-selftest --scales 124m,500m,1.5b --cache-limit-mb 512 --emit-leaderboard-row` (isolated 2D transformer-block presets `q/k/v/o` + SwiGLU `gate/up/down`, `eval_chunk_size=8` with per-chunk `model.update`):

| Hardware (RAM) | Scale | Params | Active (GiB) | Peak (GiB) | Cache (GiB) | Peak / Active | Median Step (`v0.1.3`) | `v0.1.2` Step | `v0.1.0` Step |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Apple M4` (16.0 GB) | `124m` | 123.9M | 0.586 | 0.615 | 0.308 | 1.050x | **106.94 ms** | 124.32 ms | 119.73 ms |
| `Apple M4` (16.0 GB) | `500m` | 503.3M | 2.373 | 2.433 | 0.451 | 1.025x | **249.47 ms** | 286.01 ms | 320.62 ms |
| `Apple M4` (16.0 GB) | `1.5b` | 1420.3M | 6.700 | 6.884 | 0.482 | 1.027x | **397.09 ms** | 428.92 ms | 628.16 ms |

## Reference Baseline — Stage-0 Chunked `mx.eval` Scaling (Apple M4 16 GB, MLX 0.29.3)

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

*Note: `124M` measures the in-RAM bandwidth speedup (**`3.90x`**); `500M` (`74.6x`) reflects avoiding macOS unified-memory swap thrashing when FP32 AdamW peaks at `14.262 GB` (`1.29 GB/s`).*

## Open Community Slots

| Target Tier | Example Chips | Suggested `--scales` | Status |
| :--- | :--- | :--- | :--- |
| 64 GB | M4 Pro / M4 Max | `1.5b,7b` | Open — submit via [issue form](https://github.com/a2o-labs/zipsr-mlx/issues/new?template=benchmark_submission.yml) |
| 128 GB | M3 Max / M4 Max | `7b,14b` | Open — submit via [issue form](https://github.com/a2o-labs/zipsr-mlx/issues/new?template=benchmark_submission.yml) |
| 192 GB | M2 Ultra | `14b,32b` | Open — submit via [issue form](https://github.com/a2o-labs/zipsr-mlx/issues/new?template=benchmark_submission.yml) |
| 256 GB | M3 Ultra | `32b` | Open — submit via [issue form](https://github.com/a2o-labs/zipsr-mlx/issues/new?template=benchmark_submission.yml) |
| 512 GB | M3 Ultra | `32b` (plus `mlx-lm` 70B+) | Open — submit via [issue form](https://github.com/a2o-labs/zipsr-mlx/issues/new?template=benchmark_submission.yml) |
