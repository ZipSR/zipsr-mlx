// Copyright 2026 A2O Labs (Apache-2.0).
// C++26 MLX Primitives for ZipSR-AdamW (Kernel 3/3v) and ZipSR-Muon (Kernel 2/4):
// zero-CoW donation, 16 B aligned 32t x 4 vec4 fast path with 64t scalar fallback,
// Path A (.metallib) + Path B (MTLMathModeSafe + MTLMathFloatingPointFunctionsPrecise)
// runtime compilation with [BG-MLX-1] selector fail-closed guard and P3144R2 release(),
// CommandEncoder::ConcurrentContext batch dispatch, and 16 KiB NoCopy alignment guard.

#include "zipsr_mlx_primitive.hpp"
#include "zipsr_formal_guards.hpp"

#include <dlfcn.h>
#include <sys/mman.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "mlx/allocator.h"
#include "mlx/backend/metal/device.h"
#include "mlx/ops.h"
#include "mlx/utils.h"

#ifdef __APPLE__
#include <objc/message.h>
#include <objc/runtime.h>
#endif

// [BG-R1-2]: Fail compile if upstream CMake targets silently downgrade CXX below C++23/26.
static_assert(__cplusplus > 202002L, "C++26 / c++2c dialect flag required");

#ifndef ZIPSR_ALLOW_RUNTIME_METAL_COMPILE
#define ZIPSR_ALLOW_RUNTIME_METAL_COMPILE 1
#endif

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
static_assert(
    threadgroup_launch_bounds_ok(kAdamWVec4ThreadgroupSize, 32u, 1u),
    "Kernel 3v launch width must fit in 1 SIMD-32 group");
static_assert(
    threadgroup_launch_bounds_ok(kMuonThreadgroupSize, 32u, 2u),
    "Kernel 2 launch width must not exceed 2 SIMD-32 shared reduction slots");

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

inline bool is_vec4_16b_aligned(
    const std::vector<mlx::core::array>& reads,
    const std::vector<mlx::core::array>& outputs,
    std::size_t out_base) noexcept {
  const std::array<std::uintptr_t, 7> addrs = {{
      reinterpret_cast<std::uintptr_t>(reads[0].data<std::uint8_t>()),
      reinterpret_cast<std::uintptr_t>(reads[1].data<std::uint8_t>()),
      reinterpret_cast<std::uintptr_t>(reads[2].data<std::uint8_t>()),
      reinterpret_cast<std::uintptr_t>(reads[4].data<std::uint8_t>()),
      reinterpret_cast<std::uintptr_t>(outputs[out_base + 0u].data<std::uint8_t>()),
      reinterpret_cast<std::uintptr_t>(outputs[out_base + 1u].data<std::uint8_t>()),
      reinterpret_cast<std::uintptr_t>(outputs[out_base + 3u].data<std::uint8_t>()),
  }};
  return guards::all_ptrs_vec4_aligned(addrs);
}

inline mlx::core::array ensure_row_contiguous(
    const mlx::core::array& src,
    mlx::core::Stream s) {
  // [M4-REG-2]: MLX 0.33.0 default-initializes Flags to {true, true, true} on unevaluated
  // lazy arrays (mlx/array.h:499), so flags().row_contiguous is only reliable once available.
  if (src.is_available() && src.flags().row_contiguous) {
    return src;
  }
  return mlx::core::contiguous(src, /*allow_col_major=*/false, s);
}

inline void release_non_owner_sibling_inputs(
    const std::vector<mlx::core::array>& inputs,
    std::vector<mlx::core::array>& outputs) {
  // [M4-REG-3]: MLX 0.33.0 array::make_arrays copies `inputs` into every sibling output's
  // ArrayDesc::inputs, inflating array_desc_.use_count() to outputs.size() even with zero
  // external aliases. Skip when any output is a graph tracer (autodiff / compile tracing).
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

inline const mlx::core::array& require_row_contiguous(
    const mlx::core::array& src,
    const char* slot_name) {
  if (!src.flags().row_contiguous) {
    throw std::invalid_argument(
        std::string("ZipSR MLX Primitive requires row-contiguous input for ") + slot_name +
        " (materialize via mlx::core::contiguous during graph construction).");
  }
  return src;
}

inline mlx::core::array donate_or_allocate_output(
    const std::vector<mlx::core::array>& inputs,
    std::size_t in_slot,
    mlx::core::array& out_arr,
    const mlx::core::Stream& s,
    mlx::core::metal::Device& d) {
  (void)s;
  (void)d;
  const auto& in_arr = require_row_contiguous(inputs[in_slot], "donated_state_input");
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
    out_arr.copy_shared_buffer(in_arr);
    return in_arr;
  }
  out_arr.set_data(mlx::core::allocator::malloc(out_arr.nbytes()));
  return in_arr;
}

std::string read_metal_source_file(const std::string& ext_dir) {
  std::vector<std::filesystem::path> candidates;
  if (const char* env_src = std::getenv("ZIPSR_MLX_METAL_SRC")) {
    if (env_src[0] != '\0') {
      candidates.emplace_back(env_src);
    }
  }
  if (!ext_dir.empty()) {
    candidates.push_back(std::filesystem::path(ext_dir) / "zipsr_metal.metal");
    candidates.push_back(std::filesystem::path(ext_dir) / ".." / ".." / "kernels" / "zipsr_metal.metal");
  }
  for (const auto& path : candidates) {
    if (std::filesystem::is_regular_file(path)) {
      std::ifstream ifs(path);
      std::ostringstream oss;
      oss << ifs.rdbuf();
      return oss.str();
    }
  }
  throw std::runtime_error("Path B runtime Metal compile could not locate zipsr_metal.metal");
}

#ifdef __APPLE__
struct CompileOptionsReleaser {
  MTL::CompileOptions* ptr;
  explicit CompileOptionsReleaser(MTL::CompileOptions* p) noexcept : ptr(p) {}
  CompileOptionsReleaser(const CompileOptionsReleaser&) = delete;
  CompileOptionsReleaser& operator=(const CompileOptionsReleaser&) = delete;
  ~CompileOptionsReleaser() {
    if (ptr != nullptr) {
      ptr->release();
    }
  }
};

// [FIX-MLX-1], [FIX-MLX-5] & [BG-MLX-1]: Enforce MTLMathModeSafe (0) +
// MTLMathFloatingPointFunctionsPrecise (1) via dynamic Objective-C selector probes
// with NS::UInteger types and RAII-guarded release on both normal and throw paths.
MTL::Library* compile_path_b_library(mlx::core::metal::Device& d, const std::string& ext_dir) {
  static std::once_flag once;
  static MTL::Library* cached = nullptr;
  std::call_once(once, [&]() {
    const std::string src_utf8 = read_metal_source_file(ext_dir);
    NS::String* ns_src = NS::String::string(src_utf8.c_str(), NS::UTF8StringEncoding);
    MTL::CompileOptions* opts = MTL::CompileOptions::alloc()->init();
    CompileOptionsReleaser opts_guard{opts};
    opts->setLanguageVersion(MTL::LanguageVersion3_1);
    auto responds_fn = [](MTL::CompileOptions* o, const char* sel_name) -> bool {
      SEL sel = sel_registerName(sel_name);
      return sel != nullptr &&
             static_cast<bool>(reinterpret_cast<BOOL (*)(id, SEL, SEL)>(objc_msgSend)(
                 reinterpret_cast<id>(o), sel_registerName("respondsToSelector:"), sel));
    };
    auto set_enum_fn = [](MTL::CompileOptions* o, const char* sel_name, std::size_t val) {
      SEL sel = sel_registerName(sel_name);
      reinterpret_cast<void (*)(id, SEL, NS::UInteger)>(objc_msgSend)(
          reinterpret_cast<id>(o), sel, static_cast<NS::UInteger>(val));
    };
    guards::configure_pathb_math_options(opts, responds_fn, set_enum_fn);
    NS::Error* err = nullptr;
    cached = d.mtl_device()->newLibrary(ns_src, opts, &err);
    // P3144R2: release Objective-C/metal-cpp objects via ->release(), never delete.
    opts->release();
    opts_guard.ptr = nullptr;
    if (cached == nullptr) {
      const char* msg = err ? err->localizedDescription()->utf8String() : "unknown Metal compile error";
      throw std::runtime_error(std::string("Path B runtime Metal compile failed: ") + msg);
    }
  });
  return cached;
}
#endif

MTL::Library* load_metal_library_path_a_or_b(
    mlx::core::metal::Device& d,
    const std::string& ext_dir) {
  const auto metallib_path = std::filesystem::path(ext_dir) / "zipsr_metal.metallib";
  if (std::filesystem::is_regular_file(metallib_path)) {
    return d.get_library("zipsr_metal", ext_dir);
  }
#if defined(__APPLE__) && ZIPSR_ALLOW_RUNTIME_METAL_COMPILE
  return compile_path_b_library(d, ext_dir);
#else
  return d.get_library("zipsr_metal", ext_dir);
#endif
}

void validate_eval_inputs(
    const std::vector<mlx::core::array>& inputs,
    std::size_t in_base,
    const std::vector<mlx::core::array>& outputs,
    std::size_t out_base,
    const ZipSRStaticConfig& cfg) {
  if (in_base + kAdamWInputCount > inputs.size() ||
      out_base + kAdamWOutputCount > outputs.size()) {
    throw std::invalid_argument(
        "ZipSRInplaceStepPrimitive leaf offset out of bounds for 9 inputs and 5 outputs.");
  }
  const auto& p_in = inputs[in_base + 0u];
  const auto& g_in = inputs[in_base + 1u];
  const auto& mq_in = inputs[in_base + 2u];
  const auto& ms_in = inputs[in_base + 3u];
  const auto& vq_in = inputs[in_base + 4u];
  const auto& vs_in = inputs[in_base + 5u];
  const auto& dims_seed_flags = inputs[in_base + 6u];
  const auto& fparams = inputs[in_base + 7u];
  const auto& step_u = inputs[in_base + 8u];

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
  if (g_in.shape() != p_in.shape()) {
    throw std::invalid_argument("g_in shape must equal p_in.shape() (THM-ALIAS-4).");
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
  for (std::size_t k = 0u; k < kAdamWInputCount; ++k) {
    (void)require_row_contiguous(inputs[in_base + k], "adamw_input");
  }
}

void encode_single_adamw_leaf(
    const std::vector<mlx::core::array>& inputs,
    std::size_t in_base,
    std::vector<mlx::core::array>& outputs,
    std::size_t out_base,
    const ZipSRStaticConfig& cfg,
    const mlx::core::Stream& s,
    mlx::core::metal::Device& d,
    mlx::core::metal::CommandEncoder& enc,
    MTL::Library* lib) {
  std::vector<mlx::core::array> bound_state_reads;
  bound_state_reads.reserve(kAdamWOutputCount);
  for (const auto& pair : kAdamWDonationMap) {
    bound_state_reads.push_back(
        donate_or_allocate_output(inputs, in_base + pair.input_slot, outputs[out_base + pair.output_slot], s, d));
  }
  const auto& g_read = require_row_contiguous(inputs[in_base + 1u], "g_in");
  const auto& dims_read = require_row_contiguous(inputs[in_base + 6u], "dims_seed_flags");
  const auto& fparams_read = require_row_contiguous(inputs[in_base + 7u], "fparams");
  const auto& step_u_read = require_row_contiguous(inputs[in_base + 8u], "step_u");

  const std::vector<mlx::core::array> align_reads = {
      bound_state_reads[0],
      g_read,
      bound_state_reads[1],
      bound_state_reads[2],
      bound_state_reads[3],
  };
  const bool use_vec4 = is_vec4_16b_aligned(align_reads, outputs, out_base);
  const char* kernel_name = use_vec4
      ? (cfg.bf16_grad ? "zipsr_adamw_nf4_dyn4_step_vec4_bf16g"
                       : "zipsr_adamw_nf4_dyn4_step_vec4_f32g")
      : (cfg.bf16_grad ? "zipsr_adamw_nf4_dyn4_step_bf16g"
                       : "zipsr_adamw_nf4_dyn4_step_f32g");
  auto* kernel = d.get_kernel(kernel_name, lib);
  enc.set_compute_pipeline_state(kernel);
  enc.set_input_array(bound_state_reads[0], 0);
  enc.set_input_array(g_read, 1);
  enc.set_input_array(bound_state_reads[1], 2);
  enc.set_input_array(bound_state_reads[2], 3);
  enc.set_input_array(bound_state_reads[3], 4);
  enc.set_input_array(bound_state_reads[4], 5);
  enc.set_output_array(outputs[out_base + 0u], 6);
  enc.set_output_array(outputs[out_base + 1u], 7);
  enc.set_output_array(outputs[out_base + 2u], 8);
  enc.set_output_array(outputs[out_base + 3u], 9);
  enc.set_output_array(outputs[out_base + 4u], 10);
  enc.set_input_array(dims_read, 11);
  enc.set_input_array(fparams_read, 12);
  enc.set_input_array(step_u_read, 13);

  const std::size_t n_blocks = inputs[in_base + 0u].size() / 128u;
  const std::size_t tg_threads = use_vec4 ? kAdamWVec4ThreadgroupSize : kAdamWThreadgroupSize;
  enc.dispatch_threadgroups(MTL::Size(n_blocks, 1, 1), MTL::Size(tg_threads, 1, 1));
}

void validate_muon_int8_inputs(
    const std::vector<mlx::core::array>& inputs,
    const std::vector<mlx::core::array>& outputs,
    const ZipSRMuonInt8Config& cfg) {
  if (inputs.size() != kMuonInputCount || outputs.size() != kMuonOutputCount) {
    throw std::invalid_argument("ZipSRMuonInt8Primitive expects 6 inputs and 3 outputs.");
  }
  const auto& g_in = inputs[0];
  const auto& mq_in = inputs[1];
  const auto& ms_in = inputs[2];
  if (g_in.ndim() != 2) {
    throw std::invalid_argument("ZipSRMuonInt8Primitive expects 2D g_in.");
  }
  const auto expected_g = cfg.bf16_grad ? mlx::core::bfloat16 : mlx::core::float32;
  if (g_in.dtype() != expected_g) {
    throw std::invalid_argument("g_in dtype mismatch with ZipSRMuonInt8Config.");
  }
  if (mq_in.dtype() != mlx::core::int8 || mq_in.shape() != g_in.shape()) {
    throw std::invalid_argument("mq_in must be int8 matching g_in shape.");
  }
  const int n_blk = (static_cast<int>(g_in.shape(1)) + 127) / 128;
  if (ms_in.dtype() != mlx::core::uint8 || ms_in.shape(0) != g_in.shape(0) ||
      ms_in.shape(1) != n_blk) {
    throw std::invalid_argument("ms_in must be uint8 with shape (rows, ceil(cols/128)).");
  }
  if (inputs[3].dtype() != mlx::core::uint32 || inputs[3].size() < 3u) {
    throw std::invalid_argument("muon dims must be uint32 with >= 3 elements.");
  }
  if (inputs[4].dtype() != mlx::core::float32 || inputs[4].size() < 2u) {
    throw std::invalid_argument("muon fparams must be float32 with >= 2 elements.");
  }
  if (inputs[5].dtype() != mlx::core::uint32 || inputs[5].size() < 2u) {
    throw std::invalid_argument("muon uparams must be uint32 with >= 2 elements.");
  }
  for (std::size_t k = 0u; k < kMuonInputCount; ++k) {
    (void)require_row_contiguous(inputs[k], "muon_int8_input");
  }
}

void validate_muon_wb_inputs(
    const std::vector<mlx::core::array>& inputs,
    const std::vector<mlx::core::array>& outputs,
    const ZipSRMuonWbConfig& cfg) {
  if (inputs.size() != kMuonWbInputCount || outputs.size() != kMuonWbOutputCount) {
    throw std::invalid_argument("ZipSRMuonWritebackPrimitive expects 5 inputs and 1 output.");
  }
  const auto& p_in = inputs[0];
  const auto& o_in = inputs[1];
  if (p_in.dtype() != mlx::core::uint16) {
    throw std::invalid_argument("p_in must have dtype uint16 (BF16 raw bits).");
  }
  const auto expected_o = cfg.bf16_ortho ? mlx::core::bfloat16 : mlx::core::float32;
  if (o_in.dtype() != expected_o || o_in.size() != p_in.size()) {
    throw std::invalid_argument("o_in dtype/size mismatch with ZipSRMuonWbConfig.");
  }
  if (inputs[2].dtype() != mlx::core::uint32 || inputs[2].size() < 1u) {
    throw std::invalid_argument("muon wb dims must be uint32 with >= 1 element.");
  }
  if (inputs[3].dtype() != mlx::core::float32 || inputs[3].size() < 2u) {
    throw std::invalid_argument("muon wb fparams must be float32 with >= 2 elements.");
  }
  if (inputs[4].dtype() != mlx::core::uint32 || inputs[4].size() < 6u) {
    throw std::invalid_argument("muon wb uparams must be uint32 with >= 6 elements.");
  }
  for (std::size_t k = 0u; k < kMuonWbInputCount; ++k) {
    (void)require_row_contiguous(inputs[k], "muon_wb_input");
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

MTL::Library* load_zipsr_metal_library(
    mlx::core::metal::Device& d,
    const std::string& ext_dir) {
  return load_metal_library_path_a_or_b(d, ext_dir);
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
  if (inputs.size() != kAdamWInputCount || outputs.size() != kAdamWOutputCount) {
    throw std::invalid_argument(
        "ZipSRInplaceStepPrimitive expects exactly 9 inputs and 5 outputs.");
  }
  validate_eval_inputs(inputs, 0u, outputs, 0u, cfg_);
  release_non_owner_sibling_inputs(inputs, outputs);
  auto s = stream();
  auto& d = mlx::core::metal::device(s.device);
  const std::string ext_dir = resolve_ext_dir();
  auto* lib = load_metal_library_path_a_or_b(d, ext_dir);
  auto& enc = mlx::core::metal::get_command_encoder(s);
  encode_single_adamw_leaf(inputs, 0u, outputs, 0u, cfg_, s, d, enc, lib);
}

bool ZipSRInplaceStepPrimitive::is_equivalent(
    const mlx::core::Primitive& other) const {
  const auto* o = dynamic_cast<const ZipSRInplaceStepPrimitive*>(&other);
  if (o == nullptr) {
    return false;
  }
  return cfg_.bf16_grad == o->cfg_.bf16_grad &&
         cfg_.use_cautious == o->cfg_.use_cautious &&
         cfg_.m_nf4_sr == o->cfg_.m_nf4_sr &&
         cfg_.n_rounds == o->cfg_.n_rounds;
}

std::vector<mlx::core::Shape> ZipSRInplaceStepPrimitive::output_shapes(
    const std::vector<mlx::core::array>& inputs) {
  if (inputs.size() != kAdamWInputCount) {
    throw std::invalid_argument("ZipSRInplaceStepPrimitive::output_shapes expects 9 inputs.");
  }
  return {
      inputs[0].shape(),
      inputs[2].shape(),
      inputs[3].shape(),
      inputs[4].shape(),
      inputs[5].shape(),
  };
}

void ZipSRMuonInt8Primitive::eval_cpu(
    const std::vector<mlx::core::array>& inputs,
    std::vector<mlx::core::array>& outputs) {
  (void)inputs;
  (void)outputs;
  throw std::runtime_error(
      "ZipSRMuonInt8Primitive::eval_cpu is intentionally unimplemented; use core oracle on CPU.");
}

void ZipSRMuonInt8Primitive::eval_gpu(
    const std::vector<mlx::core::array>& inputs,
    std::vector<mlx::core::array>& outputs) {
  validate_muon_int8_inputs(inputs, outputs, cfg_);
  release_non_owner_sibling_inputs(inputs, outputs);
  auto s = stream();
  auto& d = mlx::core::metal::device(s.device);

  std::vector<mlx::core::array> state_reads;
  state_reads.reserve(kMuonDonationMap.size());
  for (const auto& pair : kMuonDonationMap) {
    state_reads.push_back(
        donate_or_allocate_output(inputs, pair.input_slot, outputs[pair.output_slot], s, d));
  }
  outputs[2].set_data(mlx::core::allocator::malloc(outputs[2].nbytes()));

  const auto& g_read = require_row_contiguous(inputs[0], "muon_g_in");
  const auto& dims_read = require_row_contiguous(inputs[3], "muon_dims");
  const auto& fparams_read = require_row_contiguous(inputs[4], "muon_fparams");
  const auto& uparams_read = require_row_contiguous(inputs[5], "muon_uparams");

  auto* lib = load_metal_library_path_a_or_b(d, resolve_ext_dir());
  const char* kname = cfg_.bf16_grad ? "zipsr_muon_int8_ue8m0_packed_bf16g"
                                     : "zipsr_muon_int8_ue8m0_packed_f32g";
  auto* kernel = d.get_kernel(kname, lib);
  auto& enc = mlx::core::metal::get_command_encoder(s);
  enc.set_compute_pipeline_state(kernel);
  // 9 MLX array slots (<= 31) matching zipsr_muon_int8_ue8m0_packed_kernel ABI.
  enc.set_input_array(g_read, 0);
  enc.set_input_array(state_reads[0], 1);
  enc.set_input_array(state_reads[1], 2);
  enc.set_output_array(outputs[0], 3);
  enc.set_output_array(outputs[1], 4);
  enc.set_output_array(outputs[2], 5);
  enc.set_input_array(dims_read, 6);
  enc.set_input_array(fparams_read, 7);
  enc.set_input_array(uparams_read, 8);

  const std::size_t rows = static_cast<std::size_t>(inputs[0].shape(0));
  const std::size_t n_blk = (static_cast<std::size_t>(inputs[0].shape(1)) + 127u) / 128u;
  enc.dispatch_threadgroups(MTL::Size(n_blk, rows, 1), MTL::Size(kMuonThreadgroupSize, 1, 1));
}

bool ZipSRMuonInt8Primitive::is_equivalent(const mlx::core::Primitive& other) const {
  const auto* o = dynamic_cast<const ZipSRMuonInt8Primitive*>(&other);
  return o != nullptr && cfg_.bf16_grad == o->cfg_.bf16_grad;
}

std::vector<mlx::core::Shape> ZipSRMuonInt8Primitive::output_shapes(
    const std::vector<mlx::core::array>& inputs) {
  if (inputs.size() != kMuonInputCount) {
    throw std::invalid_argument("ZipSRMuonInt8Primitive::output_shapes expects 6 inputs.");
  }
  return {inputs[1].shape(), inputs[2].shape(), inputs[0].shape()};
}

void ZipSRMuonWritebackPrimitive::eval_cpu(
    const std::vector<mlx::core::array>& inputs,
    std::vector<mlx::core::array>& outputs) {
  (void)inputs;
  (void)outputs;
  throw std::runtime_error(
      "ZipSRMuonWritebackPrimitive::eval_cpu is intentionally unimplemented; use core oracle on CPU.");
}

void ZipSRMuonWritebackPrimitive::eval_gpu(
    const std::vector<mlx::core::array>& inputs,
    std::vector<mlx::core::array>& outputs) {
  validate_muon_wb_inputs(inputs, outputs, cfg_);
  auto s = stream();
  auto& d = mlx::core::metal::device(s.device);

  mlx::core::array p_read = donate_or_allocate_output(inputs, 0u, outputs[0], s, d);
  const auto& o_read = require_row_contiguous(inputs[1], "muon_o_in");
  const auto& dims_read = require_row_contiguous(inputs[2], "muon_wb_dims");
  const auto& fparams_read = require_row_contiguous(inputs[3], "muon_wb_fparams");
  const auto& uparams_read = require_row_contiguous(inputs[4], "muon_wb_uparams");

  auto* lib = load_metal_library_path_a_or_b(d, resolve_ext_dir());
  const char* kname = cfg_.bf16_ortho ? "zipsr_muon_bf16_sr_wb_packed_bf16o"
                                      : "zipsr_muon_bf16_sr_wb_packed_f32o";
  auto* kernel = d.get_kernel(kname, lib);
  auto& enc = mlx::core::metal::get_command_encoder(s);
  enc.set_compute_pipeline_state(kernel);
  // 6 MLX slots (<= 31) matching zipsr_muon_bf16_sr_wb_packed_kernel ABI.
  enc.set_input_array(p_read, 0);
  enc.set_input_array(o_read, 1);
  enc.set_output_array(outputs[0], 2);
  enc.set_input_array(dims_read, 3);
  enc.set_input_array(fparams_read, 4);
  enc.set_input_array(uparams_read, 5);

  const std::size_t numel = inputs[0].size();
  const std::size_t tg = numel < 256u ? numel : 256u;
  enc.dispatch_threads(MTL::Size(numel, 1, 1), MTL::Size(tg, 1, 1));
}

bool ZipSRMuonWritebackPrimitive::is_equivalent(const mlx::core::Primitive& other) const {
  const auto* o = dynamic_cast<const ZipSRMuonWritebackPrimitive*>(&other);
  return o != nullptr && cfg_.bf16_ortho == o->cfg_.bf16_ortho;
}

std::vector<mlx::core::Shape> ZipSRMuonWritebackPrimitive::output_shapes(
    const std::vector<mlx::core::array>& inputs) {
  if (inputs.size() != kMuonWbInputCount) {
    throw std::invalid_argument("ZipSRMuonWritebackPrimitive::output_shapes expects 5 inputs.");
  }
  return {inputs[0].shape()};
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
      ensure_row_contiguous(p_bf16, stream),
      ensure_row_contiguous(g_in, stream),
      ensure_row_contiguous(m_q_packed, stream),
      ensure_row_contiguous(m_scale, stream),
      ensure_row_contiguous(v_q_packed, stream),
      ensure_row_contiguous(v_scale, stream),
      ensure_row_contiguous(dims_seed_flags, stream),
      ensure_row_contiguous(fparams, stream),
      ensure_row_contiguous(step_u, stream),
  };
  std::vector<mlx::core::Shape> out_shapes = prim->output_shapes(inputs);
  std::vector<mlx::core::Dtype> out_dtypes = {
      p_bf16.dtype(), m_q_packed.dtype(), m_scale.dtype(), v_q_packed.dtype(), v_scale.dtype()};
  return mlx::core::array::make_arrays(out_shapes, out_dtypes, prim, inputs);
}

void ZipSRBatchInplaceStepPrimitive::eval_cpu(
    const std::vector<mlx::core::array>& inputs,
    std::vector<mlx::core::array>& outputs) {
  (void)inputs;
  (void)outputs;
  throw std::runtime_error(
      "ZipSRBatchInplaceStepPrimitive::eval_cpu is intentionally unimplemented; "
      "use zipsr_mlx.core.oracle on CPU or run eval_gpu on Apple Metal.");
}

void ZipSRBatchInplaceStepPrimitive::eval_gpu(
    const std::vector<mlx::core::array>& inputs,
    std::vector<mlx::core::array>& outputs) {
  const std::size_t n_leaves = cfgs_.size();
  if (inputs.size() != n_leaves * kAdamWInputCount ||
      outputs.size() != n_leaves * kAdamWOutputCount) {
    throw std::invalid_argument(
        "ZipSRBatchInplaceStepPrimitive expects 9*N inputs and 5*N outputs.");
  }
  for (std::size_t i = 0u; i < n_leaves; ++i) {
    validate_eval_inputs(
        inputs, i * kAdamWInputCount, outputs, i * kAdamWOutputCount, cfgs_[i]);
  }
  if (n_leaves == 0u) {
    return;
  }
  release_non_owner_sibling_inputs(inputs, outputs);
  auto s = stream();
  auto& d = mlx::core::metal::device(s.device);
  auto* lib = load_metal_library_path_a_or_b(d, resolve_ext_dir());
  auto& enc = mlx::core::metal::get_command_encoder(s);
  mlx::core::metal::CommandEncoder::ConcurrentContext concurrent(enc);
  for (std::size_t i = 0u; i < n_leaves; ++i) {
    encode_single_adamw_leaf(
        inputs, i * kAdamWInputCount, outputs, i * kAdamWOutputCount, cfgs_[i], s, d, enc, lib);
  }
}

bool ZipSRBatchInplaceStepPrimitive::is_equivalent(const mlx::core::Primitive& other) const {
  const auto* o = dynamic_cast<const ZipSRBatchInplaceStepPrimitive*>(&other);
  if (o == nullptr || cfgs_.size() != o->cfgs_.size()) {
    return false;
  }
  for (std::size_t i = 0u; i < cfgs_.size(); ++i) {
    if (cfgs_[i].bf16_grad != o->cfgs_[i].bf16_grad ||
        cfgs_[i].use_cautious != o->cfgs_[i].use_cautious ||
        cfgs_[i].m_nf4_sr != o->cfgs_[i].m_nf4_sr ||
        cfgs_[i].n_rounds != o->cfgs_[i].n_rounds) {
      return false;
    }
  }
  return true;
}

std::vector<mlx::core::Shape> ZipSRBatchInplaceStepPrimitive::output_shapes(
    const std::vector<mlx::core::array>& inputs) {
  const std::size_t n_leaves = cfgs_.size();
  if (inputs.size() != n_leaves * kAdamWInputCount) {
    throw std::invalid_argument(
        "ZipSRBatchInplaceStepPrimitive::output_shapes expects 9*N inputs.");
  }
  std::vector<mlx::core::Shape> shapes;
  shapes.reserve(n_leaves * kAdamWOutputCount);
  for (std::size_t i = 0u; i < n_leaves; ++i) {
    const std::size_t ib = i * kAdamWInputCount;
    shapes.push_back(inputs[ib + 0u].shape());
    shapes.push_back(inputs[ib + 2u].shape());
    shapes.push_back(inputs[ib + 3u].shape());
    shapes.push_back(inputs[ib + 4u].shape());
    shapes.push_back(inputs[ib + 5u].shape());
  }
  return shapes;
}

std::vector<std::vector<mlx::core::array>> zipsr_inplace_step_batch(
    const std::vector<std::vector<mlx::core::array>>& leaf_inputs,
    const std::vector<ZipSRStaticConfig>& leaf_cfgs,
    mlx::core::StreamOrDevice s) {
  if (leaf_inputs.size() != leaf_cfgs.size()) {
    throw std::invalid_argument("leaf_inputs and leaf_cfgs must have equal length.");
  }
  const std::size_t n_leaves = leaf_inputs.size();
  if (n_leaves == 0u) {
    return {};
  }
  auto stream = mlx::core::to_stream(s);
  std::vector<mlx::core::array> flat_inputs;
  std::vector<mlx::core::Dtype> out_dtypes;
  flat_inputs.reserve(n_leaves * kAdamWInputCount);
  out_dtypes.reserve(n_leaves * kAdamWOutputCount);
  for (std::size_t i = 0u; i < n_leaves; ++i) {
    const auto& in = leaf_inputs[i];
    if (in.size() != kAdamWInputCount) {
      throw std::invalid_argument("Each batch leaf entry must contain exactly 9 inputs.");
    }
    for (std::size_t k = 0u; k < kAdamWInputCount; ++k) {
      flat_inputs.push_back(ensure_row_contiguous(in[k], stream));
    }
    out_dtypes.push_back(in[0].dtype());
    out_dtypes.push_back(in[2].dtype());
    out_dtypes.push_back(in[3].dtype());
    out_dtypes.push_back(in[4].dtype());
    out_dtypes.push_back(in[5].dtype());
  }
  auto prim = std::make_shared<ZipSRBatchInplaceStepPrimitive>(stream, leaf_cfgs);
  std::vector<mlx::core::Shape> out_shapes = prim->output_shapes(flat_inputs);
  std::vector<mlx::core::array> flat_outs =
      mlx::core::array::make_arrays(out_shapes, out_dtypes, prim, flat_inputs);
  std::vector<std::vector<mlx::core::array>> results(n_leaves);
  for (std::size_t i = 0u; i < n_leaves; ++i) {
    const std::size_t ob = i * kAdamWOutputCount;
    results[i].assign(flat_outs.begin() + static_cast<std::ptrdiff_t>(ob),
                      flat_outs.begin() + static_cast<std::ptrdiff_t>(ob + kAdamWOutputCount));
  }
  return results;
}

std::vector<mlx::core::array> zipsr_muon_int8_step(
    const mlx::core::array& g_in,
    const mlx::core::array& mq_in,
    const mlx::core::array& ms_in,
    const mlx::core::array& dims,
    const mlx::core::array& fparams,
    const mlx::core::array& uparams,
    const ZipSRMuonInt8Config& cfg,
    mlx::core::StreamOrDevice s) {
  auto stream = mlx::core::to_stream(s);
  auto prim = std::make_shared<ZipSRMuonInt8Primitive>(stream, cfg);
  std::vector<mlx::core::array> inputs = {
      ensure_row_contiguous(g_in, stream),
      ensure_row_contiguous(mq_in, stream),
      ensure_row_contiguous(ms_in, stream),
      ensure_row_contiguous(dims, stream),
      ensure_row_contiguous(fparams, stream),
      ensure_row_contiguous(uparams, stream),
  };
  std::vector<mlx::core::Shape> out_shapes = prim->output_shapes(inputs);
  std::vector<mlx::core::Dtype> out_dtypes = {
      mlx::core::int8, mlx::core::uint8, mlx::core::uint16};
  return mlx::core::array::make_arrays(out_shapes, out_dtypes, prim, inputs);
}

mlx::core::array zipsr_muon_writeback(
    const mlx::core::array& p_in,
    const mlx::core::array& o_in,
    const mlx::core::array& dims,
    const mlx::core::array& fparams,
    const mlx::core::array& uparams,
    const ZipSRMuonWbConfig& cfg,
    mlx::core::StreamOrDevice s) {
  auto stream = mlx::core::to_stream(s);
  auto prim = std::make_shared<ZipSRMuonWritebackPrimitive>(stream, cfg);
  std::vector<mlx::core::array> inputs = {
      ensure_row_contiguous(p_in, stream),
      ensure_row_contiguous(o_in, stream),
      ensure_row_contiguous(dims, stream),
      ensure_row_contiguous(fparams, stream),
      ensure_row_contiguous(uparams, stream),
  };
  std::vector<mlx::core::Shape> out_shapes = prim->output_shapes(inputs);
  auto outs = mlx::core::array::make_arrays(out_shapes, {mlx::core::uint16}, prim, inputs);
  return outs[0];
}

}  // namespace zipsr_mlx
