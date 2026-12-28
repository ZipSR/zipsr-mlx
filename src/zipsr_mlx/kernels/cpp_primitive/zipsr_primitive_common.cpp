// Copyright 2026 A2O Labs (Apache-2.0).
// Shared C++26 donation, disjointness, row-contiguity, and 16 KiB NoCopy implementations.

#include "zipsr_primitive_common.hpp"

#include <sys/mman.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

#include "mlx/allocator.h"
#include "mlx/ops.h"

static_assert(__cplusplus > 202002L, "C++26 / c++2c dialect flag required");

namespace zipsr_mlx {

namespace {

// @formal:donation_guard require_refcount_one=true require_owned=true require_contiguous=true require_disjoint_state=true
inline bool can_donate_descriptor(const guards::DonationGuardModel& desc) noexcept {
  return desc.array_desc_use_count == 1u &&
         desc.data_use_count == 1u &&
         desc.is_owned &&
         desc.row_contiguous;
}

// @formal:threadgroup_bounds launch_threads=64 simd_width=32 shared_slots=2
inline constexpr bool threadgroup_launch_bounds_ok(
    std::size_t launch_threads,
    std::size_t simd_width,
    std::size_t shared_slots) noexcept {
  return guards::threadgroup_bounds_ok(launch_threads, simd_width, shared_slots);
}

static_assert(threadgroup_launch_bounds_ok(kAdamWThreadgroupSize, 32u, 2u), "K3 64t bounds");
static_assert(threadgroup_launch_bounds_ok(kAdamWVec4ThreadgroupSize, 32u, 1u), "K3v 32t bounds");
static_assert(threadgroup_launch_bounds_ok(kMuonThreadgroupSize, 32u, 2u), "K2 64t bounds");
static_assert(threadgroup_launch_bounds_ok(kEmbRowvThreadgroupSize, 32u, 1u), "K5 32t bounds");

}  // namespace

BufferDisjointnessIndex::BufferDisjointnessIndex(const std::vector<mlx::core::array>& inputs) {
  by_buf_.reserve(inputs.size());
  for (std::size_t i = 0u; i < inputs.size(); ++i) {
    const void* buf_ptr = inputs[i].buffer().ptr();
    const auto base = static_cast<std::uint64_t>(
        reinterpret_cast<std::uintptr_t>(inputs[i].data<std::uint8_t>()));
    const auto nbytes = static_cast<std::uint64_t>(inputs[i].nbytes());
    by_buf_[buf_ptr].push_back(IndexedInterval{i, base, nbytes});
  }
  for (auto& [ptr, vec] : by_buf_) {
    (void)ptr;
    std::sort(vec.begin(), vec.end(), [](const IndexedInterval& a, const IndexedInterval& b) {
      return a.base < b.base;
    });
  }
}

bool BufferDisjointnessIndex::is_disjoint(
    const std::vector<mlx::core::array>& inputs,
    std::size_t target_idx) const noexcept {
  const auto& target = inputs[target_idx];
  const auto it = by_buf_.find(target.buffer().ptr());
  if (it == by_buf_.end()) {
    return true;
  }
  const guards::BufferInterval ti{
      static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(target.data<std::uint8_t>())),
      static_cast<std::uint64_t>(target.nbytes()),
  };
  for (const auto& entry : it->second) {
    if (entry.slot_idx == target_idx) {
      continue;
    }
    if (entry.base >= ti.base + ti.nbytes) {
      break;
    }
    if (!guards::intervals_disjoint(ti, guards::BufferInterval{entry.base, entry.nbytes})) {
      return false;
    }
  }
  return true;
}

void validate_numel_bounds(std::size_t numel, const char* name) {
  if (!guards::numel_in_u32_range(numel)) {
    throw std::invalid_argument(
        std::string(name) + " numel must lie in (0, 4294967167].");
  }
}

// @formal:nocopy_alignment page_bytes=16384 enforced=true
void validate_nocopy_16kib_alignment(const void* base_ptr, std::size_t file_size) {
  if (base_ptr == nullptr) {
    throw std::invalid_argument("NoCopy base_ptr must be non-null.");
  }
  if (file_size == 0u || (file_size % 16384u) != 0u) {
    throw std::invalid_argument(
        "NoCopy file_size must be positive and a multiple of 16384 bytes (Apple Silicon page).");
  }
  const auto addr = reinterpret_cast<std::uintptr_t>(base_ptr);
  if ((addr % 16384u) != 0u) {
    throw std::invalid_argument(
        "NoCopy base_ptr must be aligned to 16384 bytes before newBufferWithBytesNoCopy.");
  }
}

bool buffer_intervals_disjoint(
    const mlx::core::array& a,
    const mlx::core::array& b) noexcept {
  if (a.buffer().ptr() != b.buffer().ptr()) {
    return true;
  }
  const guards::BufferInterval ia{
      static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(a.data<std::uint8_t>())),
      static_cast<std::uint64_t>(a.nbytes()),
  };
  const guards::BufferInterval ib{
      static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(b.data<std::uint8_t>())),
      static_cast<std::uint64_t>(b.nbytes()),
  };
  return guards::intervals_disjoint(ia, ib);
}

bool is_disjoint_from_other_inputs(
    const std::vector<mlx::core::array>& inputs,
    std::size_t target_idx) noexcept {
  for (std::size_t j = 0u; j < inputs.size(); ++j) {
    if (j == target_idx) {
      continue;
    }
    if (!buffer_intervals_disjoint(inputs[target_idx], inputs[j])) {
      return false;
    }
  }
  return true;
}

bool can_donate_array(const mlx::core::array& in_arr) noexcept {
  const bool donatable_rc = in_arr.is_donatable();
  const guards::DonationGuardModel guard{
      static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(in_arr.data<std::uint8_t>())),
      static_cast<std::uint64_t>(in_arr.nbytes()),
      donatable_rc ? 1u : 2u,
      donatable_rc ? 1u : 2u,
      in_arr.buffer().ptr() != nullptr,
      in_arr.flags().row_contiguous,
  };
  return guards::can_donate_descriptor(guard);
}

mlx::core::array ensure_row_contiguous(
    const mlx::core::array& src,
    mlx::core::Stream s) {
  // MLX 0.33.0 default-initializes Flags to {true, true, true} on unevaluated lazy arrays.
  if (src.is_available() && src.flags().row_contiguous) {
    return src;
  }
  return mlx::core::contiguous(src, /*allow_col_major=*/false, s);
}

const mlx::core::array& require_row_contiguous(
    const mlx::core::array& src,
    const char* slot_name) {
  if (!src.flags().row_contiguous) {
    throw std::invalid_argument(
        std::string("ZipSR MLX Primitive requires row-contiguous input for ") + slot_name +
        " (materialize via mlx::core::contiguous during graph construction).");
  }
  return src;
}

void release_non_owner_sibling_inputs(
    const std::vector<mlx::core::array>& inputs,
    std::vector<mlx::core::array>& outputs) {
  // MLX 0.33.0 array::make_arrays copies `inputs` into sibling ArrayDesc::inputs.
  for (const auto& o : outputs) {
    if (o.is_tracer()) {
      return;
    }
  }
  for (auto& o : outputs) {
    if (&o.inputs() != &inputs && o.inputs().size() == inputs.size()) {
      o.inputs().clear();
    }
  }
}

mlx::core::array donate_or_allocate_output(
    const std::vector<mlx::core::array>& inputs,
    std::size_t in_slot,
    mlx::core::array& out_arr,
    const mlx::core::Stream& s,
    mlx::core::metal::Device& d,
    const BufferDisjointnessIndex* disjoint_index) {
  (void)s;
  (void)d;
  const auto& in_arr = require_row_contiguous(inputs[in_slot], "donated_state_input");
  const bool disjoint = disjoint_index != nullptr
      ? disjoint_index->is_disjoint(inputs, in_slot)
      : is_disjoint_from_other_inputs(inputs, in_slot);
  if (can_donate_array(in_arr) && disjoint) {
    out_arr.copy_shared_buffer(in_arr);
    return in_arr;
  }
  out_arr.set_data(mlx::core::allocator::malloc(out_arr.nbytes()));
  return in_arr;
}

MmapNoCopyGuard::MmapNoCopyGuard(
    void* mapped_ptr,
    std::size_t file_size,
    std::function<void()> gpu_completion_fence)
    : mapped_ptr_(mapped_ptr),
      file_size_(file_size),
      gpu_completion_fence_(std::move(gpu_completion_fence)) {
  validate_nocopy_16kib_alignment(mapped_ptr_, file_size_);
}

MmapNoCopyGuard::~MmapNoCopyGuard() { release(); }

MmapNoCopyGuard::MmapNoCopyGuard(MmapNoCopyGuard&& other) noexcept
    : mapped_ptr_(other.mapped_ptr_),
      file_size_(other.file_size_),
      gpu_completion_fence_(std::move(other.gpu_completion_fence_)) {
  other.mapped_ptr_ = nullptr;
  other.file_size_ = 0u;
}

MmapNoCopyGuard& MmapNoCopyGuard::operator=(MmapNoCopyGuard&& other) noexcept {
  if (this != &other) {
    release();
    mapped_ptr_ = other.mapped_ptr_;
    file_size_ = other.file_size_;
    gpu_completion_fence_ = std::move(other.gpu_completion_fence_);
    other.mapped_ptr_ = nullptr;
    other.file_size_ = 0u;
  }
  return *this;
}

void MmapNoCopyGuard::release() {
  if (mapped_ptr_ == nullptr) {
    return;
  }
  if (gpu_completion_fence_) {
    gpu_completion_fence_();
  }
  ::munmap(mapped_ptr_, file_size_);
  mapped_ptr_ = nullptr;
  file_size_ = 0u;
}

}  // namespace zipsr_mlx
