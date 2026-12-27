// Copyright 2026 A2O Labs (Apache-2.0).
// C++26 MLX Primitive implementation for Mode A dense emb_rowv (12/31 Metal slots):
// all-or-nothing 4-slot donation with non-donated cold-row copy variant selection,
// [M4-REG-2] lazy row-contiguity checks, [M4-REG-3] sibling input release, and
// shared Path A / Path B safe+precise Metal library loading.

#include "zipsr_emb_rowv_primitive.hpp"
#include "zipsr_formal_guards.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "mlx/allocator.h"
#include "mlx/backend/metal/device.h"
#include "mlx/ops.h"
#include "mlx/utils.h"

static_assert(__cplusplus > 202002L, "C++26 / c++2c dialect flag required");

namespace zipsr_mlx {

namespace {

// @formal:donation_guard require_refcount_one=true require_owned=true require_contiguous=true require_disjoint_state=true
inline bool can_donate_emb_descriptor(const guards::DonationGuardModel& desc) noexcept {
  return desc.array_desc_use_count == 1u &&
         desc.data_use_count == 1u &&
         desc.is_owned &&
         desc.row_contiguous;
}

// @formal:threadgroup_bounds launch_threads=64 simd_width=32 shared_slots=2
static_assert(
    guards::threadgroup_bounds_ok(kEmbRowvThreadgroupSize, 32u, 2u),
    "emb_rowv launch width must not exceed 2 SIMD-32 shared reduction slots");

inline bool buffer_intervals_disjoint(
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

inline mlx::core::array ensure_row_contiguous(
    const mlx::core::array& src,
    mlx::core::Stream s) {
  // [M4-REG-2]: MLX 0.33.0 default-initializes Flags to {true, true, true} on lazy arrays.
  if (src.is_available() && src.flags().row_contiguous) {
    return src;
  }
  return mlx::core::contiguous(src, /*allow_col_major=*/false, s);
}

inline void release_non_owner_sibling_inputs(
    const std::vector<mlx::core::array>& inputs,
    std::vector<mlx::core::array>& outputs) {
  // [M4-REG-3]: Skip when any output is a graph tracer (compile / autodiff tracing).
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
        std::string("ZipSREmbRowvDensePrimitive requires row-contiguous input for ") + slot_name);
  }
  return src;
}

void validate_emb_rowv_inputs(
    const std::vector<mlx::core::array>& inputs,
    const std::vector<mlx::core::array>& outputs,
    const ZipSREmbRowvConfig& cfg) {
  if (inputs.size() != kEmbRowvInputCount || outputs.size() != kEmbRowvOutputCount) {
    throw std::invalid_argument(
        "ZipSREmbRowvDensePrimitive expects exactly 8 inputs and 4 outputs.");
  }
  const auto& p_in = inputs[0];
  const auto& g_in = inputs[1];
  const auto& v_row = inputs[2];
  const auto& m_q = inputs[3];
  const auto& m_sc = inputs[4];
  if (p_in.ndim() != 2 || p_in.shape(0) <= 0 || p_in.shape(1) <= 0) {
    throw std::invalid_argument("emb_rowv p_in must be non-empty 2D [V, D].");
  }
  if (p_in.dtype() != mlx::core::bfloat16) {
    throw std::invalid_argument("emb_rowv p_in must have dtype bfloat16.");
  }
  const auto expected_g = cfg.bf16_grad ? mlx::core::bfloat16 : mlx::core::float32;
  if (g_in.dtype() != expected_g || g_in.shape() != p_in.shape()) {
    throw std::invalid_argument("emb_rowv g_in dtype or shape mismatch.");
  }
  const int rows = static_cast<int>(p_in.shape(0));
  const int cols = static_cast<int>(p_in.shape(1));
  const int n_blk = (cols + 127) / 128;
  if (v_row.dtype() != mlx::core::float32 || v_row.ndim() != 1 || v_row.shape(0) != rows) {
    throw std::invalid_argument("emb_rowv v_row must be float32 with shape [V].");
  }
  if (m_q.dtype() != mlx::core::int8 || m_q.shape() != p_in.shape()) {
    throw std::invalid_argument("emb_rowv m_q_i8 must be int8 with shape [V, D].");
  }
  if (m_sc.dtype() != mlx::core::float32 || m_sc.ndim() != 2 ||
      m_sc.shape(0) != rows || m_sc.shape(1) != n_blk) {
    throw std::invalid_argument("emb_rowv m_scale_i8 must be float32 with shape [V, ceil(D/128)].");
  }
  if (inputs[5].dtype() != mlx::core::uint32 || inputs[5].size() < 8u) {
    throw std::invalid_argument("emb_rowv dims_seed_flags must be uint32 with >= 8 elements.");
  }
  if (inputs[6].dtype() != mlx::core::float32 || inputs[6].size() < 10u) {
    throw std::invalid_argument("emb_rowv fparams must be float32 with >= 10 elements.");
  }
  if (inputs[7].dtype() != mlx::core::uint32 || inputs[7].size() < 2u) {
    throw std::invalid_argument("emb_rowv step_u must be uint32 with >= 2 elements.");
  }
  for (std::size_t k = 0u; k < kEmbRowvInputCount; ++k) {
    (void)require_row_contiguous(inputs[k], "emb_rowv_input");
  }
}

bool donate_all_or_allocate(
    const std::vector<mlx::core::array>& inputs,
    std::vector<mlx::core::array>& outputs) {
  std::array<bool, kEmbRowvOutputCount> slot_ok{};
  bool all_donated = true;
  for (std::size_t i = 0u; i < kEmbRowvDonationMap.size(); ++i) {
    const auto& pair = kEmbRowvDonationMap[i];
    const auto& in_arr = require_row_contiguous(inputs[pair.input_slot], "emb_donated_input");
    const bool donatable_rc = in_arr.is_donatable();
    const guards::DonationGuardModel guard{
        static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(in_arr.data<std::uint8_t>())),
        static_cast<std::uint64_t>(in_arr.nbytes()),
        donatable_rc ? 1u : 2u,
        donatable_rc ? 1u : 2u,
        in_arr.buffer().ptr() != nullptr,
        in_arr.flags().row_contiguous,
    };
    const bool ok =
        can_donate_emb_descriptor(guard) && is_disjoint_from_other_inputs(inputs, pair.input_slot);
    slot_ok[i] = ok;
    all_donated = all_donated && ok;
  }
  for (std::size_t i = 0u; i < kEmbRowvDonationMap.size(); ++i) {
    const auto& pair = kEmbRowvDonationMap[i];
    if (slot_ok[i]) {
      outputs[pair.output_slot].copy_shared_buffer(inputs[pair.input_slot]);
    } else {
      outputs[pair.output_slot].set_data(
          mlx::core::allocator::malloc(outputs[pair.output_slot].nbytes()));
    }
  }
  return all_donated;
}

}  // namespace

void ZipSREmbRowvDensePrimitive::eval_cpu(
    const std::vector<mlx::core::array>& inputs,
    std::vector<mlx::core::array>& outputs) {
  (void)inputs;
  (void)outputs;
  throw std::runtime_error(
      "ZipSREmbRowvDensePrimitive::eval_cpu is intentionally unimplemented; "
      "use zipsr_mlx.core.emb_rowv_oracle on CPU or run eval_gpu on Apple Metal.");
}

void ZipSREmbRowvDensePrimitive::eval_gpu(
    const std::vector<mlx::core::array>& inputs,
    std::vector<mlx::core::array>& outputs) {
  validate_emb_rowv_inputs(inputs, outputs, cfg_);
  release_non_owner_sibling_inputs(inputs, outputs);
  const bool all_donated = donate_all_or_allocate(inputs, outputs);

  auto s = stream();
  auto& d = mlx::core::metal::device(s.device);
  auto* lib = load_zipsr_metal_library(d, resolve_ext_dir());
  const char* kname = all_donated
      ? (cfg_.bf16_grad ? "zipsr_emb_rowv_dense_bf16g" : "zipsr_emb_rowv_dense_f32g")
      : (cfg_.bf16_grad ? "zipsr_emb_rowv_dense_bf16g_copy" : "zipsr_emb_rowv_dense_f32g_copy");
  auto* kernel = d.get_kernel(kname, lib);
  auto& enc = mlx::core::metal::get_command_encoder(s);
  enc.set_compute_pipeline_state(kernel);
  // Exact 12/31 buffer slot ABI matching zipsr_emb_rowv_dense_kernel.
  enc.set_input_array(inputs[0], 0);
  enc.set_input_array(inputs[1], 1);
  enc.set_input_array(inputs[2], 2);
  enc.set_input_array(inputs[3], 3);
  enc.set_input_array(inputs[4], 4);
  enc.set_input_array(inputs[5], 5);
  enc.set_input_array(inputs[6], 6);
  enc.set_input_array(inputs[7], 7);
  enc.set_output_array(outputs[0], 8);
  enc.set_output_array(outputs[1], 9);
  enc.set_output_array(outputs[2], 10);
  enc.set_output_array(outputs[3], 11);

  const std::size_t rows = static_cast<std::size_t>(inputs[0].shape(0));
  enc.dispatch_threadgroups(MTL::Size(rows, 1, 1), MTL::Size(kEmbRowvThreadgroupSize, 1, 1));
}

bool ZipSREmbRowvDensePrimitive::is_equivalent(const mlx::core::Primitive& other) const {
  const auto* o = dynamic_cast<const ZipSREmbRowvDensePrimitive*>(&other);
  return o != nullptr && cfg_.bf16_grad == o->cfg_.bf16_grad;
}

std::vector<mlx::core::Shape> ZipSREmbRowvDensePrimitive::output_shapes(
    const std::vector<mlx::core::array>& inputs) {
  if (inputs.size() != kEmbRowvInputCount) {
    throw std::invalid_argument("ZipSREmbRowvDensePrimitive::output_shapes expects 8 inputs.");
  }
  return {
      inputs[0].shape(),
      inputs[2].shape(),
      inputs[3].shape(),
      inputs[4].shape(),
  };
}

std::vector<mlx::core::array> zipsr_emb_rowv_dense_step(
    const mlx::core::array& p_bf16,
    const mlx::core::array& g_in,
    const mlx::core::array& v_row,
    const mlx::core::array& m_q_i8,
    const mlx::core::array& m_scale_i8,
    const mlx::core::array& dims_seed_flags,
    const mlx::core::array& fparams,
    const mlx::core::array& step_u,
    const ZipSREmbRowvConfig& cfg,
    mlx::core::StreamOrDevice s) {
  auto stream = mlx::core::to_stream(s);
  auto prim = std::make_shared<ZipSREmbRowvDensePrimitive>(stream, cfg);
  std::vector<mlx::core::array> inputs = {
      ensure_row_contiguous(p_bf16, stream),
      ensure_row_contiguous(g_in, stream),
      ensure_row_contiguous(v_row, stream),
      ensure_row_contiguous(m_q_i8, stream),
      ensure_row_contiguous(m_scale_i8, stream),
      ensure_row_contiguous(dims_seed_flags, stream),
      ensure_row_contiguous(fparams, stream),
      ensure_row_contiguous(step_u, stream),
  };
  std::vector<mlx::core::Shape> out_shapes = prim->output_shapes(inputs);
  std::vector<mlx::core::Dtype> out_dtypes = {
      p_bf16.dtype(),
      v_row.dtype(),
      m_q_i8.dtype(),
      m_scale_i8.dtype(),
  };
  return mlx::core::array::make_arrays(out_shapes, out_dtypes, prim, inputs);
}

}  // namespace zipsr_mlx
