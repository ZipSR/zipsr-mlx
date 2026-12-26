# Changelog

All notable changes to `zipsr-mlx` are documented in this file.

## [0.1.2] - 2026-12-27

### Added & Optimized
- **Island-last optimizer scheduling (`ZipSRAdamW.step_model`)**: Partitions parameter groups so 4-bit BF16 trunk layers update first and FP32 islands update last sorted ascending by `size`, releasing trunk gradients via `flat_g.pop` before large `embed_tokens`/`lm_head` updates while preserving per-leaf `model.update` and immediate `del param, grad, p_new`.
- **Hoisted step `fparams` & cached static dispatch tuples (`metal_dispatch.py` / `adamw.py`)**: Added `build_adamw_fparams` and `build_adamw_dims_seed`; `step_model` creates exactly `2` reusable 11-element FP32 `fparams` arrays per step (decay and no-decay) and caches `(dims, seed_lo, seed_hi)` per `(name, numel, id(mx))`, passing only dynamic `(step_lo, step_hi, is_first, ...)` per leaf.
- **Unconditional MoE `.gate.` router protection (`core/policy.py`)**: Any exact `"gate"` segment under `_MOE_CONTEXT_SEGMENTS` is now protected unconditionally (lifting the `<= 256` cap to cover `384`/`512`+ expert routers without false-matching `gate_proj`), and the non-MoE 2D fallback is widened to `min(shape) <= 512`. Defaults `cautious_max_scale=None` and `m_nf4_sr=False` remain unchanged for `v0.1.x` 0-bit parity.
- **64-thread x 2-element Metal 3.1 Kernel 3 (`zipsr_adamw_nf4_dyn4_v5_{bf16g,f32g}`)**: Switched to `grid=(numel // 2, 1, 1), threadgroup=(64, 1, 1)` with one `philox4x32_7` call per pair, scalar paired loads, permanent `ushort` BF16 bit-ops + `compile_options={"math_mode": "safe"}`, disjoint `s_red[4]` (`16 B`) + `s_red_u[2]` (`8 B`) shared reductions (replacing `s_m`/`s_v`/`s_qm`/`s_qv`), packed `simd_sum(uint)` cautious alignment + `simd_all` cold-block flag, `NaN`-propagating `simd_any`/`simd_max` scale reduction, `lane == 0u` + `simd_broadcast_first` (exact `2` barriers total), and `0-bit` exact cold-block output writeback guarded strictly to `lr_wd_host == 0.0f && all_zero_grad && finite_non_neg0_weights && zero_prior_state`.
- **Documentation & tests**: Updated mocked/unit/static-hygiene/oracle tests and added `@pytest.mark.metal` `NaN`/`-0.0f`/cold-block parity tests; refreshed `assets/` SVGs/PNG, unified `README.md` top layout, and corrected `16 GB` M4 memory guidance to recommend `mx.set_cache_limit(512 * 1024 * 1024)` without capping `mx.set_wired_limit` below live peak.

### Verified on Apple Mac mini M4 (16 GB, macOS 15.3.2, Python 3.9.6, MLX 0.29.3, Metal 3.1)
- **Live parity & MoE routing (`f291626`)**: `36/36` CPU and `6/6` Metal tests pass (`0` skipped, `0` failed), `6/6` golden SHA-256 vectors `0-bit` exact, `0` FP32 ULP across all `4/4` `v5_bf16g`/`v5_f32g` step-2 combinations, `6/6` `NaN`/`-0.0f`/cold-block cases exact (including `-0.0f` weight `0x8000 -> 0x0000`), and live 3D `(384, 256, 256)` `SwitchLinear` + `(384, 512)` `.gate.` routing verified with `fparams_calls_per_step=[2, 2, 2]`.
- **Micro-bench (`zipsr-mlx-bench`)**: `1.5b` **`628.16 -> 428.92 ms`** (**`1.4645x` vs `v0.1.0`**, `peak/active` `1.014x -> 1.006x`, `6.791 -> 6.739 GB`); `500m` **`320.62 -> 286.01 ms`** (`1.121x`, `1.005x`); `124m` `119.73 -> 124.32 ms` (`1.01x`).
- **`Qwen2.5-1.5B` 20-step (`seq_len=64`, `lr=2e-5`, `0` NaN/Inf)**: default arm **`2399.5 ms`** cautious (**`1.69x` vs `v0.1.1` / `3.26x` vs `v0.1.0`**, `wall=48.96 s`) and **`2680.3 ms`** nocautious (`1.60x` vs `v0.1.1` / `3.11x` vs `v0.1.0`, `peak=13.5728 GB`); `mx.set_cache_limit(512 MB)` arm **`2438.2 ms`** nocautious (`1.75x` vs `v0.1.1`) and **`2433.7 ms`** cautious (`peak=13.5721 GB`). Note: capping `mx.set_wired_limit` at `0.75x` (`8.00 GiB`) or `1.0x` (`10.67 GiB`) `max_recommended_working_set_size` aborts with `kIOGPUCommandBufferCallbackErrorOutOfMemory` on `Qwen2.5-1.5B` (`13.57 GB` peak).

## [0.1.1] - 2026-12-26

### Added & Hardened
- Compiled FP32-island AdamW step (`mx.compile(..., shapeless=True)` with step-shared 0-D `mx.float32` scalar arrays and explicit pre-`mx.eval` buffer deletion, compatible with MLX `0.29.3` and `0.33+`).
- Native BF16 gradient input (`ushort* g_in`) for Metal Kernel 3 (`10.125 -> 8.125 B/p` per-step kernel traffic, zero-copy `view(mx.uint16)` with separate `v4_f32g` / `v4_bf16g` kernel cache keys preventing MLX `0.29.3` library thrashing) plus `step_adamw_bf16g_cpu_ref`.
- 3D/4D `SwitchLinear` MoE support with per-expert block-128 alignment invariant (`math.prod(shape[1:]) % block_size == 0`), extended 3D/4D convolution path exclusion (`conv1`, `conv2`, `conv_in`, `conv_out`, `dconv`, `dwconv`, `conv_*` / `dconv_*` / `dwconv_*`), MoE `.bias`/`.scales`/`.biases` and `gate` / `shared_expert_gate` router protection, tightened final `"output"` head matching, and `fp32_island_fn` callback override.
- On-demand FP32 tied-gradient accumulation (`len(present_grads) > 1` only) and full-path union `is_fp32_island`/`is_no_decay_param` checks across tied weights.
- Opt-in `cautious_max_scale: float | None = None` (`4.0` recommended for sparse/RL/noisy fine-tuning; `None` default preserves `v0.1.0` 0-bit golden parity; rejects Python `bool` values), single-shot `mx.float16` fallback `UserWarning`, and fail-closed Schema v1 `state_dict()` / `load_state_dict()` (zero `pickle`, `safetensors`-ready).
- Fail-closed buffer size and dtype assertions in `launch_adamw_block128` (`p_u16`, `g_in` FP32/BF16, and `q_state` `mq`/`vq`/`ms`/`vs`) plus pre-pop gradient-shape and cached-state validation in `ZipSRAdamW._step_zipsr_param` and `_step_fp32_param` so mismatched shapes or cross-model checkpoints raise `ValueError` without mutating or popping existing optimizer state.

### Verified on Apple Mac mini M4 (16 GB, macOS 15.3.2, Python 3.9.6, MLX 0.29.3)
- **Live Metal 3.1 parity**: `5/5` Metal test functions pass (`tests/metal/`), including `6/6` golden vectors 0-bit SHA-256 exact, native BF16-grad `0`-bit Metal parity (`bf16g` vs `f32g`), and bounded `cautious_max_scale` (`None`/`4.0`/`8.0`) Metal vs CPU verification.
- **Real `mlx-lm` `Qwen2.5-1.5B` leak-free 20-step re-measurement (`seq_len=64`, `lr=2e-5`, `0.000 GB` baseline, `0` NaN/Inf)**:
  - Peak unified memory reduced **`-1.304 GB` (`-8.77%`, `14.8761 -> 13.5721 GB`, `peak/active` `2.1927 -> 2.0005`)** with identical `6.7844 GB` active memory (`21.4%` below `stock_adamw_bf16_rtn` `8.626 GB`).
  - Median step latency improved **`1.9465x`** (`8328.841 -> 4278.817 ms`, wall `162.235 -> 81.61 s`) for `zipsr_mlx_nocautious` and **`1.9283x`** (`7815.134 -> 4052.782 ms`, wall `156.682 -> 77.79 s`) for `zipsr_mlx_cautious`.
  - Loss trajectory: `loss_step1 = 4.376694` (0-bit identical to `v0.1.0`), `loss_step10 = 1.717332` / `1.568107`, `loss_step20 = 2.599376` / `2.066061` (vs `v0.1.0` `2.556118` / `1.909151`).

## [0.1.0.post1] - 2026-12-26

### Changed (Metadata & Documentation Refresh Only)
- Removed the stale `Pre-PyPI` notice from `README.md` and `llms.txt` so the PyPI project landing page leads with `pip install zipsr-mlx` and `pip install "zipsr-mlx[lm]"`.
- Switched `.github/workflows/ci-package.yml` clean-venv smoke assertion from a hardcoded `"0.1.0"` string to dynamic `importlib.metadata.version("zipsr-mlx")` matching.
- Zero kernel, numerical, public ABI, or runtime-dependency changes vs `0.1.0`.

## [0.1.0] - 2026-12-26

### Added
- **Masterless ZipSR-AdamW for Apple Silicon MLX (`>=0.29`, Python `>=3.9`)**: Block-128 NF4 + Dyn4 division-free AdamW optimizer (**`3.0625 B/p`** persistent 2D trunk footprint; **`10.125 B/p`** per-step kernel read/write traffic) with automatic FP32 `Emb32` / `LN32` / router / small-tensor islands, automatic 1D no-weight-decay, tied-weight deduplication by object identity, deterministic 64-bit FNV-1a per-parameter Philox seeds, and per-leaf `mx.eval()` + `model.update` (`groups.pop(0)` + `del param`) keeping `zipsr-mlx-bench` `peak/active` at **`1.012x–1.022x`** across `124m`–`1.5b`.
- **FTZ-safe INT8-RTN + UE8M0 Muon Metal 3.1 primitive kernel**: Integer-bit magnitude reduction (`threadgroup uint s_abs_bits[128]`), `exp2(24.0f)` near-subnormal rescaling for `beta != 0` (`1e-36`/`1e-37` FTZ dead-zone immunity), and OCP MX UE8M0 `255` sentinel handling for `NaN`/`Inf` blocks. Exposed in `v0.1.0` as `step_muon_int8_cpu_ref` / internal `launch_muon_int8` primitive kernels (full `ZipSRMuon` optimizer wrapper planned for `v0.2`).
- **Host-precomputed FP32 step scalars & numerics hardening**: Host FP64-rounded `1.0 - beta1`, `1.0 - beta2`, and factored `lr_wd_host = lr * wd` (`w - lr_wd * w` preserving sub-ULP weight decay at `lr=2e-6, wd=0.01`); quiet-NaN bit (`0x0040`) preservation for low-payload NaNs in `fp32_to_bf16_sr_u16`; uniform MSL threadgroup barrier guards + `mem_device` writeback fences; and MLX `0.33+` `compile_options={"math_mode": "safe"}` probing.
- **Apple M4 Metal literal fix**: Replaced invalid `0f`/`1f` MSL literals with `0.0f`/`1.0f` across all lookup tables.
- **CLI benchmark & community leaderboard tool (`zipsr-mlx-bench`)**: Standard transformer-block presets (`124m` `123.9M`, `500m` `503.3M`, `1.5b` `1420.3M`, `7b`, `14b`, `32b`), `--cpu-selftest`, `--scales`, `--emit-leaderboard-row`, and explicit cache clearing between scales.
- **Engineering standard, packaging & CI**: Enforced A2O Linux Engineering Standard (`scripts/a2o_checkpatch.py --strict`, `total=0 clean`, Python `3.9`–`3.13` compatible), locked public ABI snapshot (`docs/PUBLIC_ABI.json`), SHA-pinned GitHub Actions CI with `tags: ["v*"]` and Python `3.9`/`3.11`/`3.13` matrix, pure-Python wheel excluding `staging/`, and brand assets (`assets/`).

### Verified on Apple Mac mini M4 (16 GB, macOS 15.3.2, Python 3.9.6, MLX 0.29.3)
- **Live Metal 3.1 parity**: `4/4` Metal test functions pass — **`6/6` golden vectors 0-bit SHA-256 exact** (`tests/fixtures/golden_vectors.json`), plus FTZ `1e-36`/`1e-37`, `NaN/Inf -> 255`, low-payload NaN (`0x7FC0`/`0xFFC0`), and sub-ULP `lr=2e-6, wd=0.01` tests.
- **Synthetic & CLI optimizer scaling**:
  - Stage-0 chunked `mx.eval`: `124M` **`3.90x`** in-RAM speedup (`167.8 -> 43.037 ms`, `3.902 -> 0.84 GB` peak); `500M` **`74.6x`** swap-cliff avoidance speedup (`10847.246 -> 145.41 ms`); `1.5B` runs in `9.957 GB` peak (`1.009x`) where FP32 AdamW (`~22.352 GB` est.) OOMs.
  - `zipsr-mlx-bench` (`m4_cli_bench_r2.json`): `124m` (`123.9M`) `0.586 / 0.599 GB` (`1.022x`, `119.73 ms`); `500m` (`503.3M`) `2.373 / 2.401 GB` (`1.012x`, `320.62 ms`); `1.5b` (`1420.3M`) `6.700 / 6.791 GB` (`1.014x`, `628.16 ms`).
- **Real `mlx-lm` `Qwen2.5-0.5B` leak-free fair 4-arm SFT (`r2`, `warmup=10` `0.1*lr->lr` + cosine to `0.1*lr`, clip `1.0`, `lr=2e-5` & `5e-5`, `0.000 GB` baseline)**:
  - `0` NaN/Inf across all arms; vs `stock_adamw_fp32`, **`49.3%` lower active memory** (`2.800 vs 5.521 GB`), **`16.5%` lower peak** (`6.763 vs 8.096 GB`), and **`1.19x–1.22x` faster steps** (`708.4–724.7 ms vs 862.6–863.1 ms`).
  - vs `stock_adamw_bf16_rtn` (`2.761 GB` active, `4.084 GB` peak, `504.3 ms/step`), `zipsr_mlx` carries `+65.6%` peak and `+40.5%–43.7%` step latency at `0.5B` due to the `27.6%` FP32 embedding island (`136.2M` params) and `290` per-leaf `mx.eval()` syncs.
- **Real `mlx-lm` `Qwen2.5-1.5B` leak-free 20-step fit proof (`r2`, `seq_len=64`, `lr=2e-5`)**:
  - `zipsr_mlx` achieves **`21.4%` (`1.842 GB`) lower steady-state active memory than `stock_adamw_bf16_rtn`** (`6.784 vs 8.626 GB`, `0` NaN/Inf; `zipsr_mlx_cautious` step-20 loss `1.9092` vs `2.4205` BF16-RTN), while full-loop peak reaches `14.876 GB` (`7815.1–8328.8 ms/step` under 16 GB wired-memory pressure) vs `11.921 GB` (`1404.4 ms/step`) for `bf16_rtn`; stock FP32 AdamW (`~17.25–23.00 GB`) cannot fit on 16 GB.
