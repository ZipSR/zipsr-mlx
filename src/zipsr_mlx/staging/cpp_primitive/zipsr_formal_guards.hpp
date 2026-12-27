// Copyright 2026 A2O Labs (Apache-2.0).
// Pure C++26 constexpr formal guards (zero Apple/MLX/nanobind header dependencies).
// Checked directly on Linux CPU with `g++ -std=c++26` and `-std=c++26 -fcontracts`.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

#include "zipsr_formal_contracts.hpp"

namespace zipsr_mlx::guards {

inline constexpr std::size_t kAppleSiliconPageBytes = 16384u;
inline constexpr std::size_t kMetalMaxBufferSlots = 31u;
inline constexpr std::size_t kVec4AlignBytes = 16u;
inline constexpr std::size_t kSimdWidth = 32u;

struct DonationPair {
  std::size_t input_slot;
  std::size_t output_slot;
};

struct BufferInterval {
  std::uint64_t base;
  std::uint64_t nbytes;
};

struct DonationGuardModel {
  std::uint64_t base;
  std::uint64_t nbytes;
  std::uint32_t array_desc_use_count;
  std::uint32_t data_use_count;
  bool is_owned;
  bool row_contiguous;
};

[[nodiscard]] inline constexpr bool can_donate_descriptor(
    const DonationGuardModel& desc) noexcept {
  return desc.array_desc_use_count == 1u &&
         desc.data_use_count == 1u &&
         desc.is_owned &&
         desc.row_contiguous;
}

[[nodiscard]] inline constexpr bool intervals_disjoint(
    const BufferInterval& a,
    const BufferInterval& b) noexcept {
  return (a.base + a.nbytes <= b.base) || (b.base + b.nbytes <= a.base);
}

[[nodiscard]] inline constexpr bool threadgroup_bounds_ok(
    std::size_t launch_threads,
    std::size_t simd_width,
    std::size_t shared_slots) noexcept {
  return launch_threads > 0u && launch_threads <= (simd_width * shared_slots);
}

[[nodiscard]] inline constexpr bool buffer_slot_count_ok(
    std::size_t static_or_mlx_slots) noexcept {
  return static_or_mlx_slots > 0u && static_or_mlx_slots <= kMetalMaxBufferSlots;
}

[[nodiscard]] inline constexpr bool nocopy_16kib_aligned(
    std::uintptr_t base_addr,
    std::size_t file_size,
    std::size_t mmap_offset = 0u) noexcept {
  return base_addr != 0u &&
         file_size > 0u &&
         (base_addr % kAppleSiliconPageBytes) == 0u &&
         (file_size % kAppleSiliconPageBytes) == 0u &&
         (mmap_offset % kAppleSiliconPageBytes) == 0u;
}

[[nodiscard]] inline constexpr bool all_ptrs_vec4_aligned(
    std::span<const std::uintptr_t> ptrs) noexcept {
  for (std::uintptr_t addr : ptrs) {
    if (addr == 0u || (addr % kVec4AlignBytes) != 0u) {
      return false;
    }
  }
  return !ptrs.empty();
}

[[nodiscard]] inline constexpr bool donation_map_excludes_readonly(
    std::span<const DonationPair> map,
    std::span<const std::size_t> readonly_slots,
    std::size_t input_count,
    std::size_t output_count) noexcept {
  for (const auto& pair : map) {
    if (pair.input_slot >= input_count || pair.output_slot >= output_count) {
      return false;
    }
    for (std::size_t ro : readonly_slots) {
      if (pair.input_slot == ro) {
        return false;
      }
    }
  }
  return true;
}

inline constexpr std::array<DonationPair, 5> kAdamWDonationPairs = {{
    {0u, 0u},
    {2u, 1u},
    {3u, 2u},
    {4u, 3u},
    {5u, 4u},
}};
inline constexpr std::array<std::size_t, 4> kAdamWReadonlySlots = {{1u, 6u, 7u, 8u}};

inline constexpr std::array<DonationPair, 2> kMuonDonationPairs = {{
    {1u, 0u},
    {2u, 1u},
}};
inline constexpr std::array<std::size_t, 4> kMuonReadonlySlots = {{0u, 3u, 4u, 5u}};

inline constexpr std::array<DonationPair, 1> kMuonWbDonationPairs = {{
    {0u, 0u},
}};
inline constexpr std::array<std::size_t, 4> kMuonWbReadonlySlots = {{1u, 2u, 3u, 4u}};

inline constexpr std::array<DonationPair, 4> kEmbRowvDonationPairs = {{
    {0u, 0u},
    {2u, 1u},
    {3u, 2u},
    {4u, 3u},
}};
inline constexpr std::array<std::size_t, 4> kEmbRowvReadonlySlots = {{1u, 5u, 6u, 7u}};

static_assert(threadgroup_bounds_ok(64u, kSimdWidth, 2u), "Kernel 2/3 64t x 2e bounds");
static_assert(threadgroup_bounds_ok(32u, kSimdWidth, 1u), "Kernel 3v 32t x 4 bounds");
static_assert(threadgroup_bounds_ok(64u, kSimdWidth, 2u), "Kernel 5 emb_rowv 64t x 2e bounds");
static_assert(buffer_slot_count_ok(14u), "Kernel 3 14/31 slots");
static_assert(buffer_slot_count_ok(13u), "Kernel 2 13/31 static slots");
static_assert(buffer_slot_count_ok(12u), "Kernel 4 12/31 static slots");
static_assert(buffer_slot_count_ok(12u), "Kernel 5 emb_rowv 12/31 slots");
static_assert(
    donation_map_excludes_readonly(kAdamWDonationPairs, kAdamWReadonlySlots, 9u, 5u),
    "AdamW donation map must never donate read-only slots");
static_assert(
    donation_map_excludes_readonly(kMuonDonationPairs, kMuonReadonlySlots, 6u, 3u),
    "Muon K2 donation map must never donate read-only slots");
static_assert(
    donation_map_excludes_readonly(kMuonWbDonationPairs, kMuonWbReadonlySlots, 5u, 1u),
    "Muon K4 donation map must never donate read-only slots");
static_assert(
    donation_map_excludes_readonly(kEmbRowvDonationPairs, kEmbRowvReadonlySlots, 8u, 4u),
    "emb_rowv K5 donation map must never donate read-only slots");

// [FIX-MLX-1] & [BG-MLX-1]: Apple-header-free Path B math-mode configurator.
// Uses integer constants (0 = MTLMathModeSafe, 1 = MTLMathFloatingPointFunctionsPrecise)
// and dynamic selector probes so older metal-cpp headers without macOS 15 wrappers compile.
inline constexpr std::size_t kMtlMathModeSafeValue = 0u;
inline constexpr std::size_t kMtlMathFpFunctionsPreciseValue = 1u;

template <typename TOpts, typename TRespondsFn, typename TSetEnumFn>
inline void configure_pathb_math_options(
    TOpts* opts,
    TRespondsFn&& responds_to_selector,
    TSetEnumFn&& set_enum_value) {
  if (responds_to_selector(opts, "setMathMode:")) {
    set_enum_value(opts, "setMathMode:", kMtlMathModeSafeValue);
  } else {
    opts->setFastMathEnabled(false);
  }
  if (!responds_to_selector(opts, "setMathFloatingPointFunctions:")) {
    throw std::runtime_error(
        "[BG-MLX-1] MTLCompileOptions lacks setMathFloatingPointFunctions:; refusing Path B");
  }
  set_enum_value(opts, "setMathFloatingPointFunctions:", kMtlMathFpFunctionsPreciseValue);
}

}  // namespace zipsr_mlx::guards
