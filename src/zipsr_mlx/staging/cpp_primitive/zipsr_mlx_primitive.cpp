// Copyright 2026 A2O Labs (Apache-2.0).
// Implementation of ZipSRInplaceStepPrimitive with aliasing-safe zero-CoW buffer donation,
// 64-thread Metal 3.1 dispatch, 14/31 packed buffer ABI, f32g/bf16g template selection,
// mx.compile equivalence + output_shapes(), dladdr .metallib resolution, and 16 KiB NoCopy guard.

#include "zipsr_mlx_primitive.hpp"

#include <dlfcn.h>
#include <sys/mman.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mlx/allocator.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/device.h"
#include "mlx/utils.h"

namespace zipsr_mlx {

namespace {

// Formal model descriptor mirroring mlx::core::array::is_donatable() (mlx/array.h:283-286).
struct DonationGuardModel {
  std::uint64_t base;
  std::uint64_t nbytes;
  std::uint32_t array_desc_use_count;
  std::uint32_t data_use_count;
  bool is_owned;
  bool row_contiguous;
};

// @formal:donation_guard require_refcount_one=true require_owned=true require_contiguous=true require_disjoint_state=true
inline bool can_donate_descriptor(const DonationGuardModel& desc) noexcept {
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
  return launch_threads > 0u && launch_threads <= (simd_width * shared_slots);
}

static_assert(
    threadgroup_launch_bounds_ok(kAdamWThreadgroupSize, 32u, 2u),
    "Kernel 3 launch width must not exceed 2 SIMD-32 shared reduction slots");

inline bool buffer_intervals_disjoint(
    const mlx::core::array& a,
    const mlx::core::array& b) noexcept {
  if (a.buffer().ptr() != b.buffer().ptr()) {
    return true;
  }
  const auto a_base = reinterpret_cast<std::uintptr_t>(a.data<std::uint8_t>());
  const auto b_base = reinterpret_cast<std::uintptr_t>(b.data<std::uint8_t>());
  const std::size_t a_bytes = a.nbytes();
  const std::size_t b_bytes = b.nbytes();
  return (a_base + a_bytes <= b_base) || (b_base + b_bytes <= a_base);
}

inline bool is_disjoint_from_other_inputs(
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

inline mlx::core::array materialize_contiguous_gpu(
    const mlx::core::array& src,
    const mlx::core::Stream& s,
    mlx::core::metal::Device& d) {
  if (src.flags().row_contiguous) {
    return src;
  }
  mlx::core::array contig(src.shape(), src.dtype(), nullptr, {});
  mlx::core::copy_gpu(src, contig, mlx::core::CopyType::General, s);
  d.add_temporary(contig, s.index);
  return contig;
}

inline mlx::core::array donate_or_allocate_output(
    const std::vector<mlx::core::array>& inputs,
    std::size_t in_slot,
    mlx::core::array& out_arr,
    const mlx::core::Stream& s,
    mlx::core::metal::Device& d) {
  const auto& in_arr = inputs[in_slot];
  const bool donatable_rc = in_arr.is_donatable();
  const DonationGuardModel guard{
      reinterpret_cast<std::uint64_t>(in_arr.data<std::uint8_t>()),
      static_cast<std::uint64_t>(in_arr.nbytes()),
      donatable_rc ? 1u : 2u,
      donatable_rc ? 1u : 2u,
      in_arr.buffer().ptr() != nullptr,
      in_arr.flags().row_contiguous,
  };
  const bool can_donate =
      can_donate_descriptor(guard) && is_disjoint_from_other_inputs(inputs, in_slot);
  if (can_donate) {
    // True zero-CoW buffer donation (THM-ALIAS-1 & THM-ALIAS-2).
    out_arr.copy_shared_buffer(in_arr);
    return in_arr;
  }
  // Safe fallback: materialize non-contiguous input via CopyType::General and
  // allocate a fresh independent output buffer so caller views are untouched.
  mlx::core::array read_src = materialize_contiguous_gpu(in_arr, s, d);
  out_arr.set_data(mlx::core::allocator::malloc(out_arr.nbytes()));
  return read_src;
}

void validate_eval_inputs(
    const std::vector<mlx::core::array>& inputs,
    const std::vector<mlx::core::array>& outputs,
    const ZipSRStaticConfig& cfg) {
  if (inputs.size() != kAdamWInputCount || outputs.size() != kAdamWOutputCount) {
    throw std::invalid_argument(
        "ZipSRInplaceStepPrimitive expects exactly 9 inputs and 5 outputs.");
  }
  const auto& p_in = inputs[0];
  const auto& g_in = inputs[1];
  const auto& mq_in = inputs[2];
  const auto& ms_in = inputs[3];
  const auto& vq_in = inputs[4];
  const auto& vs_in = inputs[5];
  const auto& dims_seed_flags = inputs[6];
  const auto& fparams = inputs[7];
  const auto& step_u = inputs[8];

  const std::size_t numel = p_in.size();
  if (numel == 0u || (numel % 128u) != 0u) {
    throw std::invalid_argument(
        "ZipSRInplaceStepPrimitive requires numel > 0 and numel % 128 == 0.");
  }
  if (p_in.dtype() != mlx::core::bfloat16) {
    throw std::invalid_argument("p_in must have dtype bfloat16 (THM-ALIAS-4).");
  }
  const auto expected_g_dtype =
      cfg.bf16_grad ? mlx::core::bfloat16 : mlx::core::float32;
  if (g_in.dtype() != expected_g_dtype) {
    throw std::invalid_argument(
        "g_in dtype does not match ZipSRStaticConfig::bf16_grad (THM-ALIAS-4).");
  }
  if (g_in.size() != numel) {
    throw std::invalid_argument("g_in size must equal p_in.size() (THM-ALIAS-4).");
  }
  const std::size_t expected_packed = numel / 2u;
  const std::size_t expected_blocks = numel / 128u;
  if (mq_in.dtype() != mlx::core::uint8 || mq_in.size() != expected_packed) {
    throw std::invalid_argument("mq_in must be uint8 with size numel / 2.");
  }
  if (vq_in.dtype() != mlx::core::uint8 || vq_in.size() != expected_packed) {
    throw std::invalid_argument("vq_in must be uint8 with size numel / 2.");
  }
  if (ms_in.dtype() != mlx::core::float32 || ms_in.size() != expected_blocks) {
    throw std::invalid_argument("ms_in must be float32 with size numel / 128.");
  }
  if (vs_in.dtype() != mlx::core::float32 || vs_in.size() != expected_blocks) {
    throw std::invalid_argument("vs_in must be float32 with size numel / 128.");
  }
  if (dims_seed_flags.dtype() != mlx::core::uint32 || dims_seed_flags.size() < 6u) {
    throw std::invalid_argument("dims_seed_flags must be uint32 with >= 6 elements.");
  }
  if (fparams.dtype() != mlx::core::float32 || fparams.size() < 11u) {
    throw std::invalid_argument("fparams must be float32 with >= 11 elements.");
  }
  if (step_u.dtype() != mlx::core::uint32 || step_u.size() < 3u) {
    throw std::invalid_argument("step_u must be uint32 with >= 3 elements.");
  }
}

}  // namespace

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

MmapNoCopyGuard::MmapNoCopyGuard(
    void* mapped_ptr,
    std::size_t file_size,
    std::function<void()> gpu_completion_fence)
    : mapped_ptr_(mapped_ptr),
      file_size_(file_size),
      gpu_completion_fence_(std::move(gpu_completion_fence)) {
  validate_nocopy_16kib_alignment(mapped_ptr_, file_size_);
}

MmapNoCopyGuard::~MmapNoCopyGuard() {
  release();
}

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
  // Explicit GPU completion barrier BEFORE munmap() to prevent in-flight Metal reads from faulting.
  if (gpu_completion_fence_) {
    gpu_completion_fence_();
  }
  ::munmap(mapped_ptr_, file_size_);
  mapped_ptr_ = nullptr;
  file_size_ = 0u;
}

std::string resolve_ext_dir() {
  if (const char* override_dir = std::getenv("ZIPSR_MLX_METALLIB_DIR")) {
    if (override_dir[0] != '\0') {
      return std::string(override_dir);
    }
  }
  Dl_info info{};
  if (dladdr(reinterpret_cast<const void*>(&resolve_ext_dir), &info) != 0 &&
      info.dli_fname != nullptr) {
    return std::filesystem::path(info.dli_fname).parent_path().string();
  }
  return "";
}

void ZipSRInplaceStepPrimitive::eval_cpu(
    const std::vector<mlx::core::array>& inputs,
    std::vector<mlx::core::array>& outputs) {
  (void)inputs;
  (void)outputs;
  throw std::runtime_error(
      "ZipSRInplaceStepPrimitive::eval_cpu is intentionally unimplemented; "
      "use zipsr_mlx.core.oracle on CPU or run eval_gpu on Apple Metal.");
}

void ZipSRInplaceStepPrimitive::eval_gpu(
    const std::vector<mlx::core::array>& inputs,
    std::vector<mlx::core::array>& outputs) {
  // THM-ALIAS-4: Validate all dtypes/shapes strictly BEFORE any allocation.
  validate_eval_inputs(inputs, outputs, cfg_);

  auto s = stream();
  auto& d = mlx::core::metal::device(s.device);

  // [BC-2A-DONATE-MAP]: Strictly donate/allocate ONLY the 5 state pairs
  // {(0,0), (2,1), (3,2), (4,3), (5,4)}. Read-only g_in (1) and scalars (6..8)
  // are never donated and are materialized contiguously when strided (D-5).
  std::vector<mlx::core::array> bound_state_reads;
  bound_state_reads.reserve(kAdamWOutputCount);
  for (const auto& pair : kAdamWDonationMap) {
    bound_state_reads.push_back(
        donate_or_allocate_output(inputs, pair.input_slot, outputs[pair.output_slot], s, d));
  }

  mlx::core::array g_read = materialize_contiguous_gpu(inputs[1], s, d);
  mlx::core::array dims_read = materialize_contiguous_gpu(inputs[6], s, d);
  mlx::core::array fparams_read = materialize_contiguous_gpu(inputs[7], s, d);
  mlx::core::array step_u_read = materialize_contiguous_gpu(inputs[8], s, d);

  // D-7: Explicitly resolve colocated zipsr_metal.metallib via dladdr ext_dir.
  const std::string ext_dir = resolve_ext_dir();
  auto* lib = d.get_library("zipsr_metal", ext_dir);
  // D-4: Static template instantiation selection (f32g vs bf16g).
  const char* kernel_name = cfg_.bf16_grad ? "zipsr_adamw_nf4_dyn4_step_bf16g"
                                           : "zipsr_adamw_nf4_dyn4_step_f32g";
  auto* kernel = d.get_kernel(kernel_name, lib);

  // D-6: Reuse MLX stream command encoder (zero private CommandBuffer / zero blocking sync).
  auto& enc = d.get_command_encoder(s.index);
  enc.set_compute_pipeline_state(kernel);

  // D-2: Packed 14/31 buffer ABI (slots 0..13, leaving 17 free slots).
  enc.set_input_array(bound_state_reads[0], 0);  // p_in
  enc.set_input_array(g_read, 1);                // g_in (read-only)
  enc.set_input_array(bound_state_reads[1], 2);  // mq_in
  enc.set_input_array(bound_state_reads[2], 3);  // ms_in
  enc.set_input_array(bound_state_reads[3], 4);  // vq_in
  enc.set_input_array(bound_state_reads[4], 5);  // vs_in
  enc.set_output_array(outputs[0], 6);           // p_out
  enc.set_output_array(outputs[1], 7);           // mq_out
  enc.set_output_array(outputs[2], 8);           // ms_out
  enc.set_output_array(outputs[3], 9);           // vq_out
  enc.set_output_array(outputs[4], 10);          // vs_out
  enc.set_input_array(dims_read, 11);            // dims_seed_flags[6]
  enc.set_input_array(fparams_read, 12);         // fparams[11]
  enc.set_input_array(step_u_read, 13);          // step_u[3]

  // D-1: Exact 64-thread threadgroup (2 SIMD-32 groups matching s_red_phi[2] / s_cold_u[2]).
  const std::size_t n_blocks = inputs[0].size() / 128u;
  enc.dispatch_threadgroups(
      MTL::Size(n_blocks, 1, 1),
      MTL::Size(kAdamWThreadgroupSize, 1, 1));
}

bool ZipSRInplaceStepPrimitive::is_equivalent(
    const mlx::core::Primitive& other) const {
  const auto* o = dynamic_cast<const ZipSRInplaceStepPrimitive*>(&other);
  if (o == nullptr) {
    return false;
  }
  // D-6: Compare ONLY static compile-time configuration flags (zero dynamic step scalars).
  return cfg_.bf16_grad == o->cfg_.bf16_grad &&
         cfg_.use_cautious == o->cfg_.use_cautious &&
         cfg_.m_nf4_sr == o->cfg_.m_nf4_sr &&
         cfg_.n_rounds == o->cfg_.n_rounds;
}

std::vector<mlx::core::Shape> ZipSRInplaceStepPrimitive::output_shapes(
    const std::vector<mlx::core::array>& inputs) {
  if (inputs.size() != kAdamWInputCount) {
    throw std::invalid_argument(
        "ZipSRInplaceStepPrimitive::output_shapes expects 9 inputs.");
  }
  return {
      inputs[0].shape(),  // p_out
      inputs[2].shape(),  // mq_out
      inputs[3].shape(),  // ms_out
      inputs[4].shape(),  // vq_out
      inputs[5].shape(),  // vs_out
  };
}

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
    const ZipSRStaticConfig& cfg,
    mlx::core::StreamOrDevice s) {
  auto stream = mlx::core::to_stream(s);
  auto prim = std::make_shared<ZipSRInplaceStepPrimitive>(stream, cfg);
  std::vector<mlx::core::array> inputs = {
      p_bf16,
      g_in,
      m_q_packed,
      m_scale,
      v_q_packed,
      v_scale,
      dims_seed_flags,
      fparams,
      step_u,
  };
  std::vector<mlx::core::Shape> out_shapes = prim->output_shapes(inputs);
  std::vector<mlx::core::Dtype> out_dtypes = {
      p_bf16.dtype(),
      m_q_packed.dtype(),
      m_scale.dtype(),
      v_q_packed.dtype(),
      v_scale.dtype(),
  };
  return mlx::core::array::make_arrays(out_shapes, out_dtypes, prim, inputs);
}

}  // namespace zipsr_mlx
