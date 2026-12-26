# Apple Silicon Community Benchmark Leaderboard

`zipsr-mlx` verifies masterless 4-bit AdamW scaling across Apple Silicon unified-memory tiers.
Submissions from **64 GB, 128 GB, 192 GB, 256 GB, and 512 GB** Macs are welcome!

## How to Submit a Verified Row

1. Install the latest `zipsr-mlx` release on macOS (Apple Silicon, MLX `>=0.29`):

   ```bash
   pip install zipsr-mlx
   # Or run from a source checkout:
   zipsr-mlx-bench --cpu-selftest --scales 124m,500m,1.5b,7b --emit-leaderboard-row
   ```

2. Open a [Benchmark Submission issue](../.github/ISSUE_TEMPLATE/benchmark_submission.yml) with the emitted Markdown row and JSON output.

## Verified Baseline — `zipsr-mlx-bench` Synthetic CLI

Measured with `zipsr-mlx-bench --cpu-selftest --scales 124m --emit-leaderboard-row` (pure linear-layer preset, `no embedding`, `model.update` + `step_model`):

| Hardware (RAM) | Scale | Params | Active | Peak | Peak / Active | Median Step |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `Apple M4` (16.0 GB) | `124m` | 70.8M | 0.335 GB | 0.475 GB | 1.421x | 54.73 ms |

## Reference Baseline — Chunked `mx.eval` Synthetic Scaling (Apple M4 16 GB, MLX 0.29.3)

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

## Open Community Slots

| Target Tier | Example Chips | Suggested `--scales` | Status |
| :--- | :--- | :--- | :--- |
| 64 GB | M4 Pro / M4 Max | `1.5b,7b` | Open — submit via issue template |
| 128 GB | M3 Max / M4 Max | `7b,14b` | Open — submit via issue template |
| 192 GB | M2 Ultra | `14b,32b` | Open — submit via issue template |
| 256 GB | M3 Ultra | `32b` | Open — submit via issue template |
| 512 GB | M3 Ultra | `32b` (plus `mlx-lm` 70B+) | Open — submit via issue template |
