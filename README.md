# ZipSR-MLX

Masterless **BF16 + stochastic rounding** and **4-bit block-128 NF4/Dyn4 AdamW** (`3.0625 B/p` trunk) plus **FTZ-safe INT8-RTN + UE8M0 Muon** Metal 3.1 kernels for **Apple Silicon MLX** (`>=0.29`, Python `>=3.9`).

Apple Silicon Macs pair large unified memory (16–512 GB) with 120–800 GB/s bandwidth — right in the memory-bandwidth-bound regime where dropping optimizer + master traffic from `16–28 B/p` to `3.0625 B/p` unlocks full-parameter fine-tuning without QLoRA adapters.

> Companion repository to [`a2o-labs/zipsr-adamw`](https://github.com/a2o-labs/zipsr-adamw) (CUDA / ROCm Triton) and [`arXiv:2612.32866`](https://arxiv.org/abs/2612.32866). Licensed under Apache-2.0.

## Installation

```bash
# On Apple Silicon macOS (automatically installs mlx>=0.29):
pip install zipsr-mlx

# Or install directly from a release wheel / source checkout:
pip install dist/zipsr_mlx-0.1.0-py3-none-any.whl
```

On Linux/x86_64, `zipsr-mlx` installs cleanly with zero `mlx` dependency so you can run the CPU oracle, static Metal checks, and ABI tests in CI.

## Quickstart (`mlx-lm` Drop-In)

```python
import mlx.core as mx
import mlx.nn as nn
from zipsr_mlx import ZipSRAdamW

opt = ZipSRAdamW(
    learning_rate=lambda step: 5e-5,  # float or callable(step) -> float
    betas=(0.9, 0.999),
    eps=1e-8,
    weight_decay=0.01,
    use_cautious=True,
)

for batch in loader:
    loss, grads = nn.value_and_grad(model, loss_fn)(model, batch)
    mx.eval(loss, grads)
    opt.step_model(model, grads)

print(opt.memory_summary())
# {"zipsr_tensors": 196, "zipsr_params": 1310195712,
#  "fp32_island_tensors": 142, "fp32_island_params": 233518592}
```

`ZipSRAdamW` evaluates each parameter update individually (`mx.eval`) so Apple Silicon unified memory stays near `peak/active ~= 1.01x` instead of doubling via whole-graph copy-on-write, and automatically keeps embeddings, norms, and small/unaligned tensors on a protected FP32 island.

## Verified Apple M4 (16 GB) Benchmarks

All measurements below were collected on an **Apple Mac mini M4 (16 GB)** running **macOS 15.3.2**, **Python 3.9.6**, and **MLX 0.29.3** (`Device(gpu, 0)`).

### 1. Synthetic Optimizer Step Scaling (Chunked `mx.eval`)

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

At `500M`, ZipSR-MLX delivers a **74.6x speedup** over stock FP32 AdamW (which spills into unified-memory thrashing) while fitting `1.5B` in `9.957 GB` peak.

### 2. Real `mlx-lm` `Qwen2.5-0.5B` Fair 4-Arm SFT (100 steps, `seq_len=128`)

All four arms share identical hyperparameters: **10-step linear warmup + cosine decay to `0.1 * lr`**, global L2 gradient clip **`1.0`**, `betas=(0.9, 0.999)`, `eps=1e-8`, `weight_decay=0.01`, `seed=42`.

| LR | Arm | Loss s1 | Loss s10 | Loss s50 | Loss s90 | Loss s100 | Active (GB) | Peak (GB) | Median ms/step | NaN/Inf |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2e-5` | `stock_adamw_fp32` | 4.9149 | 0.5283 | 0.0640 | 0.0009 | 0.1281 | 6.442 | 9.016 | 910.2 | 0 |
| `2e-5` | `stock_adamw_bf16_rtn` | 4.9133 | 0.5484 | 0.0327 | 0.0216 | 0.0222 | 3.681 | 5.004 | 504.4 | 0 |
| `2e-5` | `zipsr_mlx_nocautious` | 4.9133 | 0.9209 | 0.0644 | 0.0519 | 0.0983 | 3.720 | 7.176 | 597.8 | 0 |
| `2e-5` | `zipsr_mlx_cautious` | 4.9133 | 0.9059 | 0.0711 | 0.0611 | 0.0909 | 3.720 | 7.176 | 611.8 | 0 |
| `5e-5` | `stock_adamw_fp32` | 4.9149 | 0.7540 | 0.0085 | 0.0003 | 0.2394 | 6.442 | 9.016 | 912.2 | 0 |
| `5e-5` | `stock_adamw_bf16_rtn` | 4.9133 | 0.7917 | 0.0028 | 0.0687 | 0.0556 | 3.681 | 5.004 | 504.8 | 0 |
| `5e-5` | `zipsr_mlx_nocautious` | 4.9133 | 0.5261 | 0.0909 | 0.0601 | 0.0527 | 3.720 | 7.176 | 597.3 | 0 |
| `5e-5` | `zipsr_mlx_cautious` | 4.9133 | 0.5568 | 0.0522 | 0.0568 | 0.0522 | 3.720 | 7.176 | 612.0 | 0 |

**Honest engineering notes:**
- Under fair warmup + clipping, `stock_adamw_fp32` converges cleanly (reaching `0.0009` / `0.0003` at step 90, with final-batch fluctuations at step 100 on the cycling synthetic SFT stream). Both `zipsr_mlx_cautious` and `zipsr_mlx_nocautious` converge cleanly with **0 NaN/Inf**, **42.2% lower active memory** (`3.720 vs 6.442 GB`), **20.4% lower peak** (`7.176 vs 9.016 GB`), and **1.49x–1.53x faster** steps (`597–612 ms vs 910–912 ms`).
- On `Qwen2.5-0.5B`, the tied `151,936`-vocab embedding + norms place **136.2M / 494.0M params (27.6%)** on the FP32-protected island, so ZipSR's active memory sits close to pure `bf16_rtn` (`3.720 vs 3.681 GB`). As model size grows to `1.5B`, `7B`, and `32B+`, the FP32 embedding fraction shrinks sharply (`15.1%` at `1.5B`).
- On short 100-step memorization micro-SFT at `2e-5–5e-5`, naive BF16-RTN also converges; the BF16 ULP dead zone appears on long-horizon / low-LR pretraining and annealing where stochastic rounding preserves unbiased updates (see [`arXiv:2612.32866`](https://arxiv.org/abs/2612.32866)).

### 3. Real `mlx-lm` `Qwen2.5-1.5B` 16 GB M4 Fit Proof (20 steps, `seq_len=64`, `lr=2e-5`)

| Arm | Loss s1 | Loss s10 | Loss s20 | Active (GB) | Peak (GB) | Median ms/step | NaN/Inf |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `zipsr_mlx_cautious` | 4.3767 | 1.4014 | 1.9102 | 9.660 | 16.013 | 3528.4 | 0 |
| `zipsr_mlx_nocautious` | 4.3767 | 1.7116 | 2.6001 | 9.660 | 16.013 | 3496.8 | 0 |

`196` 2D trunk tensors (`1,310,195,712` params, **84.9%**) run in 4-bit ZipSR state; `142` embedding/norm tensors (`233,518,592` params, **15.1%**) stay protected in FP32. Peak `16.013 GB` touches macOS unified-memory swap headroom on a 16 GB machine (explaining the `~3.5 s/step` throughput), whereas stock FP32 AdamW requires `~22.4+ GB` active before activations and cannot fit.

## Live Metal 3.1 Bit-Exactness (`4/4` 0-bit SHA-256)

| Kernel / Vector | SHA-256 (4x16 hex) | Apple M4 Status |
| :--- | :--- | :--- |
| `philox4x32_7` | `916a4912f7e1beae:eb0a4325af8a8148:5f27b98689b1997b:5ea5c1f66bd54d72` | 0-bit exact |
| `bf16_sr_special` | `2bc977b227e77ef1:f6c185c17f5d696f:4f72d52631fc8a9c:c92a0d314c4ec2d2` | 0-bit exact |
| `muon_int8_ue8m0_edges` | `fd5c2733612cf837:e866004d9c97b981:9129df5bb804c2c4:fb42ae30dd3f8b29` | 0-bit exact |
| `adamw_block128_nf4_dyn4` | `2f19a6c5045337ec:d0093012a2e2edce:4d8e481ab38fa46a:9451cb67ce899d1f` | 0-bit exact |
| Muon step 1 (`is_first=True`, `(3, 200)`) | `6f5217279f2f2fac:6b09b2526c3841b9:d659da70d78f6f61:0cb5bc988e2e968a` | 0-bit exact |
| Muon step 2 (`is_first=False`, `beta=0.95`, `(3, 200)`) | `4b1e53cb71d4149b:e6693a53844789d7:c48bd9b482e74f8b:a88a74ed4807b6b9` | 0-bit exact |

Three platform-specific fixes guarantee 0-bit reproducibility on Apple Silicon Metal 3.1:
1. **Valid MSL float literals**: `0f`/`1f` (rejected by Metal's compiler as octal/decimal constants) replaced with `0.0f`/`1.0f`.
2. **FTZ-immune subnormal reduction in Muon**: `zipsr_muon_int8_ue8m0_kernel` reduces magnitudes in `threadgroup uint s_abs_bits[128]` and scales subnormals via integer mantissa bits (`exp2(-22.0f)`), preventing Apple M4 flush-to-zero drift on `1e-38f`.
3. **Host-precomputed FP32 step scalars**: computing `1.0 - beta1` in FP64 on the host before casting to FP32 (`0x3dcccccd`) eliminates the Metal FP32 `1.0f - 0.9f` (`0x3dccccd0`) discrepancy that previously caused a `7.45e-9` max momentum scale delta.

## Community Leaderboard (64 / 128 / 256 / 512 GB Macs Wanted)

Have an M3/M4 Max or M2/M3 Ultra? Run one command and submit your result to [`docs/LEADERBOARD.md`](docs/LEADERBOARD.md) via our [Benchmark Submission issue template](.github/ISSUE_TEMPLATE/benchmark_submission.yml):

```bash
zipsr-mlx-bench --cpu-selftest --scales 124m,500m,1.5b,7b --emit-leaderboard-row
```

## Optional C++ `Primitive` (Zero-CoW Donation Path)

A staged C++ MLX `Primitive` skeleton using `is_donatable()` + `copy_shared_buffer()` lives under `src/zipsr_mlx/staging/cpp_primitive/` (see `STAGING_MANIFEST.md`) for future zero-CoW in-place buffer reuse without changing the pure-Python `v0.1.0` wheel.

## Repository Checks

```bash
ruff format --check src tests
ruff check src tests
python3 -B scripts/a2o_checkpatch.py --strict
pytest tests/cpu/ -v
pytest tests/metal/ -v   # on Apple Silicon macOS with MLX installed
```
