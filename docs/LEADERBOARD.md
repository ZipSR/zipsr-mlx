# Apple Silicon Community Benchmark Leaderboard

`zipsr-mlx` follows the **6-axis Apple Silicon fair benchmark protocol** (`hardware_scope: "universal_apple_silicon_m1_to_m6"`) covering masterless 4-bit AdamW scaling (**`3.0625 B/p`** persistent 2D trunk footprint; **`8.125 B/p`** per-step kernel traffic with native BF16 gradients) across unified-memory tiers (**16 GB, 64 GB, 128 GB, 192 GB, 256 GB, and 512 GB**).

> **IMPORTANT — Isolated Trunk Micro-Benchmark vs End-to-End `mlx-lm` Full-Loop Training**:
> `zipsr-mlx-bench` measures **isolated optimizer steps only** (no forward/backward activation graphs). Full-loop offline `mlx-lm` training peaks, `TTQ`, and side-by-side unclipped controls are reported separately below.

## 6-Axis Fair Benchmark Protocol

1. **Axis 1 — Unshrunk Real Vocab Tiers**: `1.5b-emb` (`V=151,936`), `3b-emb` (`V=151,936`, ~`3.095B`), `7b-emb` (`V=152,064`, ~`7.610B`); E2E verifies `config.json` `vocab_size` fail-closed (`vocab_shrunk: false`).
2. **Axis 2 — Orthogonal `2x2` Attribution**: explicit `compute_dtype`, `optimizer_state_mode`, `trainer_mode` (`single_graph` / `p1a_two_stage` / `p1b_layerwise_optin`), `grad_checkpoint`, `grad_clip_norm`, `qkv_fused`, and `same_framework_control_id`.
3. **Axis 3 — Memory Hygiene & Zero Swap**: pre/post `sysctl vm.swapusage` (`swap_delta_mb == 0.0`), `rss_gib`, `active_gib`, `peak_gib`, `cache_limit_mb=512`, `wired_limit_modified: false` (any violation sets `fair_valid: false`).
4. **Axis 4 — Long-Horizon Convergence Scope**: `val_curve`, `final_delta_val_loss_nats` (gate `<= +0.010`), `tail_quarter_slope_non_divergent`, and `convergence_scope` (`"long_horizon_eligible"` only when `steps >= 2000 && seeds >= 2`, else `"smoke_validation_curve"`).
5. **Axis 5 — Time-to-Quality (`TTQ`)**: `tokens_per_sec`, `wall_s_total`, and `ttq_wall_s` (`null` if target loss not reached).
6. **Axis 6 — Cross-Gen Silicon Transparency**: `chip`, `metal_arch`, `os_version`, `ram_gib`, `mlx_version`, `backend_actual`, `metal_compile_path`, and `hardware_scope: "universal_apple_silicon_m1_to_m6"`.

## How to Submit a Verified Row

```bash
pip install "zipsr-mlx[cpp]"
zipsr-mlx-build-ext
zipsr-mlx-bench --backend cpp_ext --scales 500m,1.5b,moe-switch --cache-limit-mb 512 --emit-leaderboard-row
zipsr-mlx-bench --backend cpp_ext --emb-state-mode lazy_row_v_int8_m --scales 1.5b-emb --cache-limit-mb 512 --emit-leaderboard-row
# Zero-MLX static pre-flight memory plan (16 KiB Apple Silicon page aligned):
zipsr-mlx-bench --plan-memory --scales 500m,1.5b,1.5b-emb,moe-switch
# Add 3b-emb, 7b-emb, 14b, or 32b on >=32 GB / 64 GB / 128 GB unified-memory Macs
```

## Verified Apple M4 (16.0 GiB) — C++26 Zero-CoW Extension (`v0.2.0` Anchor, `mlx 0.33.0`, Path B `safe+precise`, `wired_limit_modified=false`)

Measured on an **Apple Mac mini M4 (16.0 GiB, `applegpu_g16g`)** (`macOS 15.3.2`, `Python 3.12.13`, `MLX 0.33.0`, `AppleClang 17.0.0 -std=c++26`, `--cache-limit-mb 512`). Path A `.metallib` is locally `not_checked` (CLT-only macOS without Xcode).

| Hardware (RAM) | Scale | Tier | Emb Mode | Params | Active (GiB) | Peak (GiB) | Peak / Active | Swap Δ (MB) | Median Step (ms) | Eff. GB/s |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Apple M4` (16.0 GiB) | `500m` | `Tier-S` | `fp32` | 503.3M | 2.373 | 2.373 | **1.000x** | 0.0 | **61.51** | **66.49** |
| `Apple M4` (16.0 GiB) | `1.5b` | `Tier-M` | `fp32` | 1420.3M | 6.700 | 6.700 | **1.000x** | 0.0 | **158.96** | **72.60** |
| `Apple M4` (16.0 GiB) | `1.5b` | `Tier-M` | `fp32` (`metal_py`) | 1420.3M | 6.700 | 7.108 | 1.061x | 0.0 | 364.94 | 31.62 |
| `Apple M4` (16.0 GiB) | `moe-switch` | `Tier-S` | `fp32` | 839.4M | 3.965 | 3.972 | **1.002x** | 0.0 | **97.47** | **69.97** |
| `Apple M4` (16.0 GiB) | `1.5b-emb` | `Tier-M` | `row_v_int8_m` | 1653.7M | 7.794 | 7.794 | **1.000x** | 0.0 | **186.09** | **72.20** |
| `Apple M4` (`applegpu_g16g`) | `1.5b-emb` | `Tier-M` | `lazy_row_v_int8_m` | 1653.7M | **7.360** | 8.020 | 1.090x | **0.0** | **184.26** | **72.92** |

## Hard-Offline 6-Axis E2E Summary (`scripts/bench_e2e_offline.py`, Apple M4 16.0 GiB, `Qwen2.5-1.5B` `V=151,936`, `vocab_shrunk=false`)

> **Fairness note & Three-Regime Selection (`BG-W2-P1B-04`, `MF-W2-04`)**: `make_compiled_trainer(..., split_stages="auto")` is the default compiled trainer: it fuses into a single graph when unclipped (`Regime A`, `406.58 ms / 6.479 GiB`) and switches to two-stage `P1a` when `max_grad_norm` or `grad_scale` is set (`Regime B`, `seq=64`: `690.18 ms / 8.643 GiB` vs `v0.2.0` single-graph clip `896.87 ms / 11.415 GiB`; `seq=512 + grad_ckpt`: `2,193.33 ms / 9.229 GiB` vs `2,728.04 ms / 9.205 GiB`). Two-stage splitting never beats single-graph fusion without clipping (explicit `split_stages=True` noclip is `437.91 ms / 7.801 GiB`). Opt-in `P1b` (`make_layerwise_compiled_trainer(..., experimental_p1b=True)`, `Regime C`) trades **`+47.6%` step latency** (`599.35` vs `405.93 ms`) for **`-1.1107 GiB` peak reduction** (`5.3687` vs `6.4794 GiB`) at `seq=64`, and reduces peak by **`-3.8529 GiB`** vs `r3` `P1a + grad_ckpt` (`5.3765` vs `9.2294 GiB`) at `+27.6%` latency (`2,799.26` vs `2,193.33 ms`) at `seq=512` without `grad_ckpt`.

| Arm / Trainer Mode | `seq_len` / Steps | Clip Norm | `grad_ckpt` | Active (GiB) | Peak (GiB) | Swap Δ (MB) | Med ms/step | tok/s | `TTQ` (s) | Scope |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `stock_adamw_bf16_rtn` (`v0.2.0`) | 64 / 20 | 1.0 | `false` | 8.626 | 13.431 | `n/a` | 8,237.09 | 7.8 | `n/a` | `v0.2.0` anchor |
| `ZipSRAdamWMLX` `row_v_int8_m` (`v0.2.0`) | 64 / 20 | 1.0 | `false` | 4.401 | 11.415 | `n/a` | 896.87 | 71.4 | `n/a` | `v0.2.0` anchor |
| `ZipSRAdamWMLX` `row_v_int8_m` (`v0.2.0`) | 512 / 10 | 1.0 | `true` | 4.401 | 9.205 | `n/a` | 2,728.04 | 187.7 | `n/a` | `v0.2.0` anchor |
| `single_graph` (`noclip`, control, `r3`) | 64 / 10 | `null` | `false` | 4.401 | **6.479** | **0.0** | **405.93** | **157.66** | `n/a` | `smoke_validation_curve` |
| `p1a` (`noclip`, `split_stages="auto"`, `r3`) | 64 / 10 | `null` | `false` | 4.401 | **6.479** | **0.0** | **406.58** | **157.41** | `n/a` | `smoke_validation_curve` |
| `p1a` (`noclip`, `split_stages=True`, `r3`) | 64 / 10 | `null` | `false` | 4.401 | 7.801 | **0.0** | 437.91 | 146.15 | `n/a` | `smoke_validation_curve` |
| `p1a_two_stage` (`clip=1.0`, `r3`) | 64 / 10 | 1.0 | `false` | 4.401 | 8.643 | **0.0** | 690.18 | 92.73 | `n/a` | `smoke_validation_curve` |
| `p1b_layerwise_optin` (`chunked_ce`) | 64 / 10 | `null` | `false` | 4.401 | **5.369** | **0.0** | 599.35 | 106.78 | 3.19 | `smoke_validation_curve` |
| `p1a_two_stage` (`clip=1.0`, `gc`, `r3`) | 512 / 6 | 1.0 | `true` | 4.401 | 9.229 | **0.0** | **2,193.33** | **233.44** | `n/a` | `smoke_validation_curve` |
| `p1b_layerwise_optin` (no `gc`) | 512 / 6 | `null` | `false` | 4.401 | **5.377** | **0.0** | 2,799.26 | 182.91 | 14.04 | `smoke_validation_curve` |

## Apple M3+ Dynamic Caching `zipsr_bf16_syrk` 3-Arm M4 Ablation (`metal_architecture_gen = 16`)

Independent hardware-mechanism verification inspired by [`ml-explore/mlx#5298`](https://github.com/ml-explore/mlx/issues/5298) (and `@zcbenz`'s public technical notes) — not an official Apple endorsement. Single SIMD-32 `Kernel 3v` already uses `0 B` `threadgroup` memory.

| Arm | Kernel / Scratch Layout | Threadgroup Bytes | vs Arm 0 TG | L2-Resident Aligned (`<= 4096`, `18` shapes) | L2 Cliff (`k >= 8192`) | Parity |
| :--- | :--- | ---: | ---: | :--- | :--- | :--- |
| **Arm 0** | Baseline separate tiles | `10.75 KiB` | baseline | baseline | baseline | `0-bit` sym |
| **Arm 1** | Universal `union` scratch | `8.75 KiB` | **`-18.6%`** | median `-0.56%` (fallback path) | **safe fallback** | `0-bit` exact |
| **Arm 2** | Gated `direct_l1` (`arch_gen >= 15`) | **`2.00 KiB`** | **`-81.4%`** | **`18/18` wins (`+5.63% .. +26.78%`, med `+16.3%`)** | `-10.78%`, `-36.84%`, `-46.29%` (fallback to Arm 1) | `0-bit` exact |

## `v0.2.3` 3D MoE `O(1)` Lazy Decay & `plan_memory()` 4-Scale M4 Calibration

| 3D MoE Case (`8` cosine steps, `beta=0.95`, `wd=0.05`) | Peak / Active | `wd_err` vs Analytic (`0.995508`) | `double_flush` | `lazy` / `eager` ms/step | Speedup |
| :--- | ---: | ---: | :--- | ---: | ---: |
| `[8, 512, 512]` (`auto`) | **`1.4493x`** | **`0.00166`** | `1 -> 0` (`0-bit`) | `33.93` / `41.341` | **`1.218x`** |
| `[64, 512, 512]` (`k_cur=8 < E`) | **`1.327x`** | **`0.00166`** | `1 -> 0` (`0-bit`) | `109.337` / `111.531` | **`1.02x`** |

| Preset (`plan_memory()`, `16,384` B page) | `emb_state_mode` | `persistent_bytes_exact` | Actual Persist (B) | Persist Err | `peak_bytes_estimated` | Actual Peak (B) | Peak Err |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `500m` | `fp32` | `1,541,406,720` | `1,541,413,844` | **`-0.0005%`** | `2,594,652,160` | `2,548,047,178` | **`+1.829%`** |
| `1.5b` | `fp32` | `4,353,556,480` | `4,353,563,268` | **`-0.0002%`** | `7,310,458,880` | `7,194,156,026` | **`+1.6166%`** |
| `1.5b-emb` | `row_v_int8_m` | `5,061,607,424` | `5,061,614,212` | **`-0.0001%`** | `8,502,870,016` | `8,368,954,494` | **`+1.6001%`** |
| `moe-switch` | `fp32` | `2,576,351,232` | `2,576,354,660` | **`-0.0001%`** | `4,327,342,080` | `4,267,707,893` | **`+1.3973%`** |

## Open Community Slots

| Target Tier | Example Chips | Suggested `--scales` | Status |
| :--- | :--- | :--- | :--- |
| 64 GB | M4 Pro / M4 Max | `1.5b-emb,3b-emb,7b-emb` | Open — submit via [issue form](https://github.com/a2o-labs/zipsr-mlx/issues/new?template=benchmark_submission.yml) |
| 128 GB | M3 Max / M4 Max | `7b-emb,14b` | Open — submit via [issue form](https://github.com/a2o-labs/zipsr-mlx/issues/new?template=benchmark_submission.yml) |
| 192 GB | M2 Ultra | `14b,32b` | Open — submit via [issue form](https://github.com/a2o-labs/zipsr-mlx/issues/new?template=benchmark_submission.yml) |
| 256 GB | M3 Ultra | `32b` | Open — submit via [issue form](https://github.com/a2o-labs/zipsr-mlx/issues/new?template=benchmark_submission.yml) |
| 512 GB | M3 Ultra | `32b` (plus `mlx-lm` 70B+) | Open — submit via [issue form](https://github.com/a2o-labs/zipsr-mlx/issues/new?template=benchmark_submission.yml) |
