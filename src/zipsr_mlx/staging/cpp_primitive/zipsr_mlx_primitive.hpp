// Copyright 2026 A2O Labs (Apache-2.0).
// C++ MLX Primitive for zero-CoW in-place ZipSR-AdamW updates on Apple Silicon.
// Closes D-1..D-8: 64-thread dispatch, 14/31 packed buffer ABI, f32g/bf16g templates,
// aliasing-safe donation with [BC-2A-DONATE-MAP], CopyType::General non-contiguous
// materialization, mx.compile first-class graph equivalence & output_shapes(),
// dladdr colocated .metallib resolution, and 16384-byte NoCopy alignment guards.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "mlx/array.h"
#include "mlx/primitives.h"
#include "mlx/stream.h"
#include "mlx/utils.h"

namespace zipsr_mlx {

// Static compile-time configuration ONLY (D-6).
// All dynamic step scalars (lr, inv_bc1, inv_sqrt_bc2, lr_wd_host, step_lo/hi,
// is_first, seed_lo/hi, cautious_min_phi) are passed as mx.array inputs[6..8]
// so mx.compile achieves 100% cache hit across steps and parameter tensors.
struct ZipSRStaticConfig {
  bool bf16_grad = false;
  uint32_t use_cautious = 1u;
  uint32_t m_nf4_sr = 0u;
  uint32_t n_rounds = 7u;
};

// Binding contract [BC-2A-DONATE-MAP] (D-5 / THM-ALIAS-2):
// eval_gpu takes 9 inputs:
//   [0]=p_in, [1]=g_in (READ-ONLY), [2]=mq_in, [3]=ms_in, [4]=vq_in, [5]=vs_in,
//   [6]=dims_seed_flags, [7]=fparams, [8]=step_u
// and produces 5 outputs:
//   [0]=p_out, [1]=mq_out, [2]=ms_out, [3]=vq_out, [4]=vs_out.
// Donation pairs are strictly locked to {(0,0), (2,1), (3,2), (4,3), (5,4)}.
// Read-only g_in (input slot 1) and scalar arrays (input slots 6..8) MUST NEVER donate.
struct DonationPair {
  std::size_t input_slot;
  std::size_t output_slot;
};

inline constexpr std::size_t kAdamWInputCount = 9u;
inline constexpr std::size_t kAdamWOutputCount = 5u;
inline constexpr std::size_t kAdamWThreadgroupSize = 64u;
inline constexpr std::size_t kAppleSiliconPageBytes = 16384u;

inline constexpr std::array<DonationPair, kAdamWOutputCount> kAdamWDonationMap = {{
    {0u, 0u},  // p_in  -> p_out
    {2u, 1u},  // mq_in -> mq_out
    {3u, 2u},  // ms_in -> ms_out
    {4u, 3u},  // vq_in -> vq_out
    {5u, 4u},  // vs_in -> vs_out
}};

// Fail-closed 16384-byte alignment pre-check for mmap(offset=0) / newBufferWithBytesNoCopy (D-8).
void validate_nocopy_16kib_alignment(const void* base_ptr, std::size_t file_size);

// RAII wrapper for whole-file mmap(offset=0) backed Metal NoCopy buffers.
// Invokes an explicit GPU completion barrier callback prior to munmap() on teardown.
class MmapNoCopyGuard {
 public:
  MmapNoCopyGuard(
      void* mapped_ptr,
      std::size_t file_size,
      std::function<void()> gpu_completion_fence);
  ~MmapNoCopyGuard();

  MmapNoCopyGuard(const MmapNoCopyGuard&) = delete;
  MmapNoCopyGuard& operator=(const MmapNoCopyGuard&) = delete;
  MmapNoCopyGuard(MmapNoCopyGuard&& other) noexcept;
  MmapNoCopyGuard& operator=(MmapNoCopyGuard&& other) noexcept;

  const void* data() const noexcept { return mapped_ptr_; }
  std::size_t size() const noexcept { return file_size_; }
  void release();

 private:
  void* mapped_ptr_ = nullptr;
  std::size_t file_size_ = 0u;
  std::function<void()> gpu_completion_fence_;
};

// Resolves directory containing zipsr_mlx_ext*.so via dladdr (or ZIPSR_MLX_METALLIB_DIR override).
std::string resolve_ext_dir();

class ZipSRInplaceStepPrimitive : public mlx::core::Primitive {
 public:
  ZipSRInplaceStepPrimitive(mlx::core::Stream stream, ZipSRStaticConfig cfg)
      : mlx::core::Primitive(stream), cfg_(cfg) {}

  void eval_cpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override;

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override;

  bool is_equivalent(const mlx::core::Primitive& other) const override;

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override;

  const char* name() const override { return "ZipSRInplaceStepPrimitive"; }

  const ZipSRStaticConfig& config() const noexcept { return cfg_; }

 private:
  ZipSRStaticConfig cfg_;
};

// Launches the donated in-place ZipSR step returning (p, m_q, m_scale, v_q, v_scale).
// Inputs (9 arrays):
//   (p_bf16, g_in, m_q_packed, m_scale, v_q_packed, v_scale, dims_seed_flags, fparams, step_u)
std::vector<mlx::core::array> zipsr_inplace_step(
    const mlx::core::array& p_bf16,
    const mlx::core::array& g_in,
    const mlx::core::array& m_q_packed,
    const mlx::core::array& m_scale,
    const mlx::core::array& v_q_packed,
    const mlx::core::array& v_scale,
    const mlx::core::array& dims_seed_flags,
    const mlx::core::array& fparams,
    const mlx::core::array& step_u,
    const ZipSRStaticConfig& cfg = {},
    mlx::core::StreamOrDevice s = {});

}  // namespace zipsr_mlx
