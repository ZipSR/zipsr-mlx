// Copyright 2026 A2O Labs (Apache-2.0).
// Shared constants, donation guards, O(N) disjointness index, and 16 KiB NoCopy guard.
// Zero nanobind header leakage.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <unordered_map>
#include <vector>

#include "mlx/array.h"
#include "mlx/backend/metal/device.h"
#include "mlx/stream.h"
#include "zipsr_formal_guards.hpp"

namespace zipsr_mlx {

inline mlx::core::metal::CommandEncoder& get_metal_command_encoder(
    mlx::core::metal::Device& d,
    const mlx::core::Stream& s) {
  (void)d;
  return mlx::core::metal::get_command_encoder(s);
}

using DonationPair = guards::DonationPair;

inline constexpr std::size_t kAdamWInputCount = 9u;
inline constexpr std::size_t kAdamWOutputCount = 5u;
inline constexpr std::size_t kAdamWThreadgroupSize = 64u;
inline constexpr std::size_t kAdamWVec4ThreadgroupSize = 32u;
inline constexpr std::size_t kAdamWVec4MidThreadgroupSize = 128u;
inline constexpr std::size_t kAdamWVec4LargeThreadgroupSize = 256u;
inline constexpr std::size_t kAdamWBatchChunkSize = 16u;
inline constexpr std::size_t kAdamWConcurrentMaxNumel = 65536u;
inline constexpr std::size_t kMuonInputCount = 6u;
inline constexpr std::size_t kMuonOutputCount = 3u;
inline constexpr std::size_t kMuonThreadgroupSize = 64u;
inline constexpr std::size_t kMuonWbInputCount = 5u;
inline constexpr std::size_t kMuonWbOutputCount = 1u;
inline constexpr std::size_t kEmbRowvInputCount = 8u;
inline constexpr std::size_t kEmbRowvOutputCount = 4u;
inline constexpr std::size_t kEmbRowvThreadgroupSize = 32u;
inline constexpr std::size_t kAppleSiliconPageBytes = guards::kAppleSiliconPageBytes;
inline constexpr std::size_t kMaxKernelNumel = guards::kMaxKernelNumel;

inline constexpr std::array<DonationPair, kAdamWOutputCount> kAdamWDonationMap = {{
    {0u, 0u},  // p_in  -> p_out
    {2u, 1u},  // mq_in -> mq_out
    {3u, 2u},  // ms_in -> ms_out
    {4u, 3u},  // vq_in -> vq_out
    {5u, 4u},  // vs_in -> vs_out
}};

inline constexpr std::array<DonationPair, 2u> kMuonDonationMap = {{
    {1u, 0u},  // mq_in -> mq_out
    {2u, 1u},  // ms_in -> ms_out
}};

inline constexpr std::array<DonationPair, 1u> kMuonWbDonationMap = {{
    {0u, 0u},  // p_in -> p_out
}};

inline constexpr std::array<DonationPair, kEmbRowvOutputCount> kEmbRowvDonationMap = {{
    {0u, 0u},  // p_in     -> p_out
    {2u, 1u},  // v_row_in -> v_row_out
    {3u, 2u},  // m_q_in   -> m_q_out
    {4u, 3u},  // m_sc_in  -> m_sc_out
}};

struct IndexedInterval {
  std::size_t slot_idx;
  std::uint64_t base;
  std::uint64_t nbytes;
};

class BufferDisjointnessIndex {
 public:
  explicit BufferDisjointnessIndex(const std::vector<mlx::core::array>& inputs);
  [[nodiscard]] bool is_disjoint(
      const std::vector<mlx::core::array>& inputs,
      std::size_t target_idx) const noexcept;

 private:
  std::unordered_map<const void*, std::vector<IndexedInterval>> by_buf_;
};

void validate_numel_bounds(std::size_t numel, const char* name);
void validate_nocopy_16kib_alignment(const void* base_ptr, std::size_t file_size);

bool buffer_intervals_disjoint(
    const mlx::core::array& a,
    const mlx::core::array& b) noexcept;

bool is_disjoint_from_other_inputs(
    const std::vector<mlx::core::array>& inputs,
    std::size_t target_idx) noexcept;

bool can_donate_array(const mlx::core::array& in_arr) noexcept;

mlx::core::array ensure_row_contiguous(
    const mlx::core::array& src,
    mlx::core::Stream s);

const mlx::core::array& require_row_contiguous(
    const mlx::core::array& src,
    const char* slot_name);

void release_non_owner_sibling_inputs(
    const std::vector<mlx::core::array>& inputs,
    std::vector<mlx::core::array>& outputs);

mlx::core::array donate_or_allocate_output(
    const std::vector<mlx::core::array>& inputs,
    std::size_t in_slot,
    mlx::core::array& out_arr,
    const mlx::core::Stream& s,
    mlx::core::metal::Device& d,
    const BufferDisjointnessIndex* disjoint_index = nullptr);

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

}  // namespace zipsr_mlx
