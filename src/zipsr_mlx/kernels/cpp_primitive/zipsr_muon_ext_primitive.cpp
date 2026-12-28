// Copyright 2026 A2O Labs (Apache-2.0).
// C++26 MLX Primitives: ZipSRMuonIndexedWriteback (3D MoE) and ZipSRBf16Syrk (symmetric Gram).
// Strict two-phase eval_gpu (zero enc.add_temporary on outputs).

#include "zipsr_muon_ext_primitive.hpp"
#include "zipsr_metal_library.hpp"

#include <concepts>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "mlx/allocator.h"
#include "mlx/backend/metal/device.h"

static_assert(__cplusplus > 202002L, "C++26 / c++2c dialect flag required");

namespace zipsr_mlx {

namespace {

void validate_muon_idx_wb(
    const std::vector<mlx::core::array>& inputs,
    const std::vector<mlx::core::array>& outputs,
    const ZipSRMuonIdxWbConfig& cfg) {
  if (inputs.size() != kMuonIdxWbInputCount || outputs.size() != kMuonIdxWbOutputCount) {
    throw std::invalid_argument(
        "ZipSRMuonIndexedWritebackPrimitive expects 6 inputs and 1 output.");
  }
  const auto& p_3d = inputs[0];
  const auto& o_win = inputs[1];
  const auto& slot = inputs[2];
  if (p_3d.ndim() != 3 || p_3d.shape(0) <= 0 || p_3d.shape(1) <= 0 || p_3d.shape(2) <= 0) {
    throw std::invalid_argument("p_3d must be non-empty 3D [E, D_out, D_in].");
  }
  validate_numel_bounds(p_3d.size(), "ZipSRMuonIndexedWritebackPrimitive p_3d");
  if (p_3d.dtype() != mlx::core::bfloat16 && p_3d.dtype() != mlx::core::uint16) {
    throw std::invalid_argument("p_3d must be bfloat16 or uint16.");
  }
  const auto exp_o = cfg.bf16_ortho ? mlx::core::bfloat16 : mlx::core::float32;
  if (o_win.ndim() != 3 || o_win.dtype() != exp_o ||
      o_win.shape(1) != p_3d.shape(1) || o_win.shape(2) != p_3d.shape(2)) {
    throw std::invalid_argument("o_win dtype/shape mismatch with p_3d.");
  }
  if (slot.dtype() != mlx::core::int32 || slot.ndim() != 1 || slot.shape(0) != p_3d.shape(0)) {
    throw std::invalid_argument("expert_slot must be int32[E].");
  }
  if (cfg.win_count_e >= 0) {
    if (cfg.win_count_e == 0 || cfg.win_start_e < 0 ||
        static_cast<std::int64_t>(cfg.win_start_e) + cfg.win_count_e > p_3d.shape(0)) {
      throw std::invalid_argument("Invalid win_start_e/win_count_e for p_3d.");
    }
    if (inputs[3].dtype() != mlx::core::uint32 || inputs[3].size() < 5u) {
      throw std::invalid_argument("Windowed muon_idx_wb dims must be uint32[5].");
    }
  }
  for (std::size_t k = 0u; k < kMuonIdxWbInputCount; ++k) {
    (void)require_row_contiguous(inputs[k], "muon_idx_wb_input");
  }
}

template <typename DevT>
concept HasArchitectureGen = requires(const DevT& dev) {
  { dev.get_architecture_gen() } -> std::convertible_to<int>;
};

template <typename DevT>
inline int query_metal_arch_gen(const DevT& dev) noexcept {
  if constexpr (HasArchitectureGen<DevT>) {
    return static_cast<int>(dev.get_architecture_gen());
  } else {
    return 0;
  }
}

void validate_bf16_syrk(
    const std::vector<mlx::core::array>& inputs,
    const std::vector<mlx::core::array>& outputs) {
  if (inputs.size() != 2u || outputs.size() != 1u) {
    throw std::invalid_argument("ZipSRBf16SyrkPrimitive expects 2 inputs and 1 output.");
  }
  const auto& x = inputs[0];
  if ((x.ndim() != 2 && x.ndim() != 3) || x.dtype() != mlx::core::bfloat16) {
    throw std::invalid_argument("ZipSRBf16SyrkPrimitive expects 2D or 3D bfloat16 x_in.");
  }
  if (inputs[1].dtype() != mlx::core::uint32 || inputs[1].size() < 4u) {
    throw std::invalid_argument("ZipSRBf16SyrkPrimitive dims must be uint32[4].");
  }
  validate_numel_bounds(x.size(), "ZipSRBf16SyrkPrimitive x_in");
  (void)require_row_contiguous(x, "bf16_syrk_x");
  (void)require_row_contiguous(inputs[1], "bf16_syrk_dims");
}

}  // namespace

void ZipSRMuonIndexedWritebackPrimitive::eval_cpu(
    const std::vector<mlx::core::array>& inputs,
    std::vector<mlx::core::array>& outputs) {
  (void)inputs;
  (void)outputs;
  throw std::runtime_error("ZipSRMuonIndexedWritebackPrimitive::eval_cpu is unimplemented.");
}

void ZipSRMuonIndexedWritebackPrimitive::eval_gpu(
    const std::vector<mlx::core::array>& inputs,
    std::vector<mlx::core::array>& outputs) {
  // Phase 1: validate & donate/allocate strictly before encoder bind.
  validate_muon_idx_wb(inputs, outputs, cfg_);
  release_non_owner_sibling_inputs(inputs, outputs);
  BufferDisjointnessIndex di(inputs);
  auto s = stream();
  auto& d = mlx::core::metal::device(s.device);
  mlx::core::array p_read = donate_or_allocate_output(inputs, 0u, outputs[0], s, d, &di);
  const bool is_donated = (outputs[0].buffer().ptr() == p_read.buffer().ptr());
  const bool use_windowed = is_donated && cfg_.win_count_e > 0;

  // Phase 2: bind & dispatch only.
  auto* lib = load_zipsr_metal_library(d, resolve_ext_dir());
  const char* kname = use_windowed
      ? (cfg_.bf16_ortho ? "zipsr_muon_indexed_wb_win_bf16o" : "zipsr_muon_indexed_wb_win_f32o")
      : (cfg_.bf16_ortho ? "zipsr_muon_indexed_wb_bf16o" : "zipsr_muon_indexed_wb_f32o");
  auto* kernel = get_cached_kernel(d, lib, kname);
  auto& enc = get_metal_command_encoder(d, s);
  enc.set_compute_pipeline_state(kernel);
  enc.set_input_array(p_read, 0);
  enc.set_input_array(inputs[1], 1);
  enc.set_input_array(inputs[2], 2);
  enc.set_output_array(outputs[0], 3);
  enc.set_input_array(inputs[3], 4);
  enc.set_input_array(inputs[4], 5);
  enc.set_input_array(inputs[5], 6);

  const std::size_t mat_numel =
      static_cast<std::size_t>(inputs[0].shape(1)) * static_cast<std::size_t>(inputs[0].shape(2));
  const std::size_t numel =
      use_windowed ? (static_cast<std::size_t>(cfg_.win_count_e) * mat_numel) : inputs[0].size();
  const std::size_t tg = numel < 256u ? numel : 256u;
  enc.dispatch_threads(MTL::Size(numel, 1, 1), MTL::Size(tg, 1, 1));
}

bool ZipSRMuonIndexedWritebackPrimitive::is_equivalent(const mlx::core::Primitive& other) const {
  const auto* o = dynamic_cast<const ZipSRMuonIndexedWritebackPrimitive*>(&other);
  return o != nullptr && cfg_.bf16_ortho == o->cfg_.bf16_ortho &&
         cfg_.win_start_e == o->cfg_.win_start_e && cfg_.win_count_e == o->cfg_.win_count_e;
}

std::vector<mlx::core::Shape> ZipSRMuonIndexedWritebackPrimitive::output_shapes(
    const std::vector<mlx::core::array>& inputs) {
  return {inputs[0].shape()};
}

void ZipSRBf16SyrkPrimitive::eval_cpu(
    const std::vector<mlx::core::array>& inputs,
    std::vector<mlx::core::array>& outputs) {
  (void)inputs;
  (void)outputs;
  throw std::runtime_error("ZipSRBf16SyrkPrimitive::eval_cpu is unimplemented.");
}

void ZipSRBf16SyrkPrimitive::eval_gpu(
    const std::vector<mlx::core::array>& inputs,
    std::vector<mlx::core::array>& outputs) {
  // Phase 1: validate & allocate output strictly before encoder bind (never add_temporary output).
  validate_bf16_syrk(inputs, outputs);
  release_non_owner_sibling_inputs(inputs, outputs);
  outputs[0].set_data(mlx::core::allocator::malloc(outputs[0].nbytes()));

  // Phase 2: bind & dispatch only.
  auto s = stream();
  auto& d = mlx::core::metal::device(s.device);
  const auto& x = inputs[0];
  const std::size_t batch = (x.ndim() == 3) ? static_cast<std::size_t>(x.shape(0)) : 1u;
  const std::size_t m_dim = static_cast<std::size_t>(x.shape(x.ndim() - 2));
  const std::size_t n_dim = static_cast<std::size_t>(x.shape(x.ndim() - 1));
  const std::size_t s_dim = cfg_.tall ? n_dim : m_dim;
  const std::size_t k_dim = cfg_.tall ? m_dim : n_dim;
  const bool use_direct_l1 = ((s_dim % 64u) == 0u) && ((k_dim % 8u) == 0u) &&
                             (k_dim <= 4096u) && (s_dim <= 4096u) &&
                             (query_metal_arch_gen(d) >= 15);
  const char* kname = use_direct_l1 ? "zipsr_bf16_syrk_direct_l1" : "zipsr_bf16_syrk";
  auto* lib = load_zipsr_metal_library(d, resolve_ext_dir());
  auto* kernel = get_cached_kernel(d, lib, kname);
  auto& enc = get_metal_command_encoder(d, s);
  enc.set_compute_pipeline_state(kernel);
  enc.set_input_array(inputs[0], 0);
  enc.set_output_array(outputs[0], 1);
  enc.set_input_array(inputs[1], 2);

  const std::size_t n_tiles = (s_dim + 63u) / 64u;
  const std::size_t n_upper = (n_tiles * (n_tiles + 1u)) / 2u;
  enc.dispatch_threadgroups(MTL::Size(n_upper, 1u, batch), MTL::Size(256u, 1u, 1u));
}

int metal_architecture_gen() {
  auto s = mlx::core::default_stream(mlx::core::Device::gpu);
  auto& d = mlx::core::metal::device(s.device);
  return query_metal_arch_gen(d);
}

bool ZipSRBf16SyrkPrimitive::is_equivalent(const mlx::core::Primitive& other) const {
  const auto* o = dynamic_cast<const ZipSRBf16SyrkPrimitive*>(&other);
  return o != nullptr && cfg_.tall == o->cfg_.tall;
}

std::vector<mlx::core::Shape> ZipSRBf16SyrkPrimitive::output_shapes(
    const std::vector<mlx::core::array>& inputs) {
  const auto& x = inputs[0];
  const int m_dim = static_cast<int>(x.shape(x.ndim() - 2));
  const int n_dim = static_cast<int>(x.shape(x.ndim() - 1));
  const int s_dim = cfg_.tall ? n_dim : m_dim;
  if (x.ndim() == 3) {
    return {{x.shape(0), s_dim, s_dim}};
  }
  return {{s_dim, s_dim}};
}

mlx::core::array zipsr_muon_indexed_writeback(
    const mlx::core::array& p_3d,
    const mlx::core::array& o_win,
    const mlx::core::array& expert_slot,
    const mlx::core::array& dims,
    const mlx::core::array& fparams,
    const mlx::core::array& uparams,
    const ZipSRMuonIdxWbConfig& cfg,
    mlx::core::StreamOrDevice s) {
  auto stream = mlx::core::to_stream(s);
  auto prim = std::make_shared<ZipSRMuonIndexedWritebackPrimitive>(stream, cfg);
  std::vector<mlx::core::array> inputs = {
      ensure_row_contiguous(p_3d, stream), ensure_row_contiguous(o_win, stream),
      ensure_row_contiguous(expert_slot, stream), ensure_row_contiguous(dims, stream),
      ensure_row_contiguous(fparams, stream), ensure_row_contiguous(uparams, stream),
  };
  auto outs = mlx::core::array::make_arrays(prim->output_shapes(inputs), {p_3d.dtype()}, prim, inputs);
  return outs[0];
}

mlx::core::array zipsr_bf16_syrk(
    const mlx::core::array& x_in,
    const mlx::core::array& dims,
    const ZipSRBf16SyrkConfig& cfg,
    mlx::core::StreamOrDevice s) {
  auto stream = mlx::core::to_stream(s);
  auto prim = std::make_shared<ZipSRBf16SyrkPrimitive>(stream, cfg);
  std::vector<mlx::core::array> inputs = {
      ensure_row_contiguous(x_in, stream), ensure_row_contiguous(dims, stream),
  };
  auto outs = mlx::core::array::make_arrays(prim->output_shapes(inputs), {mlx::core::bfloat16}, prim, inputs);
  return outs[0];
}

}  // namespace zipsr_mlx
