---
owner: a2o-labs/zipsr-mlx maintainers
entered_on: 2026-12-26
sunset_date: 2027-03-26
silicon_exit_criteria: Verified C++ nanobind build + zero-CoW is_donatable()/copy_shared_buffer() peak/active <= 1.01x and >= 1.15x end-to-end step speedup over chunked mx.eval on Apple M4/M4 Max/M4 Ultra
promotion_target: src/zipsr_mlx/kernels/cpp_primitive/
---

# C++ MLX `Primitive` Zero-CoW Extension Skeleton (Staging)

This directory holds the optional `nanobind` + `cmake` C++ MLX `Primitive` skeleton for in-place buffer donation (`is_donatable()` + `copy_shared_buffer()`).
Because pure-Python per-tensor chunked `mx.eval` already achieves `peak/active = 1.009x` at `1.5B` on Apple M4 16GB, the C++ extension remains isolated in `staging/` until it passes silicon build and speedup exit criteria across Apple Silicon generations.
