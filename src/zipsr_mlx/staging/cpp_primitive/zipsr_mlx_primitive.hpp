// Copyright 2026 A2O Labs (Apache-2.0).
// C++ MLX Primitive headers for zero-CoW in-place ZipSR-AdamW (Kernel 3/3v) and
// ZipSR-Muon (Kernel 2/4) updates on Apple Silicon.
// Zero nanobind header leakage: Python bindings live strictly in bindings.cpp.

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

namespace MTL {
class Library;
}

namespace mlx::core::metal {
class Device;
}

namespace zipsr_mlx {

// Static compile-time configuration ONLY (D-6).
struct ZipSRStaticConfig {
  bool bf16_grad = false;
  uint32_t use_cautious = 1u;
  uint32_t m_nf4_sr = 0u;
  uint32_t n_rounds = 7u;
};

struct ZipSRMuonInt8Config {
  bool bf16_grad = false;
};

struct ZipSRMuonWbConfig {
  bool bf16_ortho = false;
};

struct DonationPair {
  std::size_t input_slot;
  std::size_t output_slot;
};

inline constexpr std::size_t kAdamWInputCount = 9u;
inline constexpr std::size_t kAdamWOutputCount = 5u;
inline constexpr std::size_t kAdamWThreadgroupSize = 64u;
inline constexpr std::size_t kAdamWVec4ThreadgroupSize = 32u;
inline constexpr std::size_t kMuonInputCount = 6u;
inline constexpr std::size_t kMuonOutputCount = 3u;
inline constexpr std::size_t kMuonThreadgroupSize = 64u;
inline constexpr std::size_t kMuonWbInputCount = 5u;
inline constexpr std::size_t kMuonWbOutputCount = 1u;
inline constexpr std::size_t kAppleSiliconPageBytes = 16384u;

inline constexpr std::array<DonationPair, kAdamWOutputCount> kAdamWDonationMap = {{
    {0u, 0u},  // p_in  -> p_out
    {2u, 1u},  // mq_in -> mq_out
    {3u, 2u},  // ms_in -> ms_out
    {4u, 3u},  // vq_in -> vq_out
    {5u, 4u},  // vs_in -> vs_out
}};

inline constexpr std::array<DonationPair, 2u> kMuonDonationMap = {{
    {1u, 0u},  // mq_in -> mq_out (g_in slot 0 and scalars 3..5 NEVER donate)
    {2u, 1u},  // ms_in -> ms_out
}};

inline constexpr std::array<DonationPair, 1u> kMuonWbDonationMap = {{
    {0u, 0u},  // p_in -> p_out (o_in slot 1 and scalars 2..4 NEVER donate)
}};

void validate_nocopy_16kib_alignment(const void* base_ptr, std::size_t file_size);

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

std::string resolve_ext_dir();
MTL::Library* load_zipsr_metal_library(
    mlx::core::metal::Device& d,
    const std::string& ext_dir);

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

class ZipSRMuonInt8Primitive : public mlx::core::Primitive {
 public:
  ZipSRMuonInt8Primitive(mlx::core::Stream stream, ZipSRMuonInt8Config cfg)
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

  const char* name() const override { return "ZipSRMuonInt8Primitive"; }

 private:
  ZipSRMuonInt8Config cfg_;
};

class ZipSRMuonWritebackPrimitive : public mlx::core::Primitive {
 public:
  ZipSRMuonWritebackPrimitive(mlx::core::Stream stream, ZipSRMuonWbConfig cfg)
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

  const char* name() const override { return "ZipSRMuonWritebackPrimitive"; }

 private:
  ZipSRMuonWbConfig cfg_;
};

// [FIX-MLX-2]: True lazy multi-leaf batch Primitive (9*N flat inputs -> 5*N flat outputs).
class ZipSRBatchInplaceStepPrimitive : public mlx::core::Primitive {
 public:
  ZipSRBatchInplaceStepPrimitive(mlx::core::Stream stream, std::vector<ZipSRStaticConfig> cfgs)
      : mlx::core::Primitive(stream), cfgs_(std::move(cfgs)) {}

  void eval_cpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override;

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override;

  bool is_equivalent(const mlx::core::Primitive& other) const override;

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override;

  const char* name() const override { return "ZipSRBatchInplaceStepPrimitive"; }

 private:
  std::vector<ZipSRStaticConfig> cfgs_;
};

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

// Dispatches multiple independent AdamW leaves under one CommandEncoder::ConcurrentContext.
std::vector<std::vector<mlx::core::array>> zipsr_inplace_step_batch(
    const std::vector<std::vector<mlx::core::array>>& leaf_inputs,
    const std::vector<ZipSRStaticConfig>& leaf_cfgs,
    mlx::core::StreamOrDevice s = {});

std::vector<mlx::core::array> zipsr_muon_int8_step(
    const mlx::core::array& g_in,
    const mlx::core::array& mq_in,
    const mlx::core::array& ms_in,
    const mlx::core::array& dims,
    const mlx::core::array& fparams,
    const mlx::core::array& uparams,
    const ZipSRMuonInt8Config& cfg = {},
    mlx::core::StreamOrDevice s = {});

mlx::core::array zipsr_muon_writeback(
    const mlx::core::array& p_in,
    const mlx::core::array& o_in,
    const mlx::core::array& dims,
    const mlx::core::array& fparams,
    const mlx::core::array& uparams,
    const ZipSRMuonWbConfig& cfg = {},
    mlx::core::StreamOrDevice s = {});

}  // namespace zipsr_mlx
