# Changelog

All notable changes to `zipsr-mlx` are documented in this file.

## [0.1.0] - 2026-12-26

### Added
- **Masterless ZipSR-AdamW for Apple Silicon MLX (`>=0.29`, Python `>=3.9`)**: Block-128 NF4 + Dyn4 division-free AdamW optimizer (`3.0625 B/p` trunk state + weights) with automatic FP32 `Emb32` / `LN32` / small-tensor islands and chunked per-parameter `mx.eval()` keeping synthetic `peak/active` down to `1.009x` at 1.5B scale.
- **FTZ-safe INT8-RTN + UE8M0 Muon Metal 3.1 kernel**: Integer-bit magnitude reduction (`threadgroup uint s_abs_bits[128]`) eliminating Apple M4 flush-to-zero subnormal drift, verified 0-bit SHA-256 exact on both step 1 and step 2+ (`is_first=False, beta=0.95, nesterov=True`, non-128-multiple columns).
- **Host-precomputed FP32 AdamW step scalars**: Eliminates `1.0f - 0.9f` (`0x3dccccd0`) vs FP64-rounded (`0x3dcccccd`) cross-platform scalar rounding drift, delivering **4/4 0-bit SHA-256 live Metal 3.1 parity** against the NumPy CPU oracle.
- **Apple M4 Metal literal fix**: Replaced invalid `0f`/`1f` MSL literals with `0.0f`/`1.0f` across all lookup tables.
- **CLI benchmark & community leaderboard tool (`zipsr-mlx-bench`)**: Supports `--cpu-selftest`, `--scales 124m,500m,1.5b,...`, and `--emit-leaderboard-row`, with explicit cache clearing between scales.
- **Engineering standard & CI**: Enforced A2O Linux Engineering Standard (`scripts/a2o_checkpatch.py --strict`, `total=0 clean`), locked public ABI snapshot (`docs/PUBLIC_ABI.json`), SHA-pinned GitHub Actions CI, and optional staged C++ MLX `Primitive` skeleton (`src/zipsr_mlx/staging/cpp_primitive/`).

### Verified on Apple Mac mini M4 (16 GB, macOS 15.3.2, MLX 0.29.3)
- Live Metal 3.1 parity: `4/4` golden vectors 0-bit SHA-256 exact + multi-step Muon (`is_first=False`) 0-bit exact.
- Synthetic scaling: `500M` `74.6x` speedup over stock FP32 AdamW (`145.41 ms` vs `10847.246 ms`); `1.5B` runs in `9.957 GB` peak (`peak/active = 1.009x`) where stock FP32 AdamW OOMs.
- Real `mlx-lm` `Qwen2.5-0.5B` fair 4-arm SFT (`warmup=10`, cosine to `0.1*lr`, clip `1.0`, `lr=2e-5` and `5e-5`): `0` NaN/Inf, `42.2%` lower active memory (`3.720 vs 6.442 GB`), `1.49x–1.53x` faster than stock FP32 AdamW (`597–612 ms` vs `910–912 ms`).
- Real `mlx-lm` `Qwen2.5-1.5B` 20-step fit proof (`seq_len=64`, `lr=2e-5`): completes cleanly on 16 GB M4 (`active=9.660 GB`, `peak=16.013 GB`, `0` NaN/Inf).
