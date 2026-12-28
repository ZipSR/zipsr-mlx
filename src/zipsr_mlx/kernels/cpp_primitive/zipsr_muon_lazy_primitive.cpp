// Copyright 2026 A2O Labs (Apache-2.0).
// C++26 MLX Primitives for 3D MoE O(1) lazy decay (strict two-phase eval_gpu).

#include "zipsr_muon_lazy_primitive.hpp"
#include "zipsr_metal_library.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "mlx/allocator.h"
#include "mlx/backend/metal/device.h"

static_assert(__cplusplus > 202002L, "C++26 / c++2c dialect flag required");

namespace zipsr_mlx {

namespace {

void validate_muon_lazy_int8(
    const std::vector<mlx::core::array>& inputs,
    const std::vector<mlx::core::array>& outputs,
    const ZipSRMuonLazyInt8Config& cfg) {
  if (inputs.size() != kMuonLazyInt8InputCount || outputs.size() != kMuonLazyInt8OutputCount) {
    throw std::invalid_argument("ZipSRMuonLazyInt8Primitive expects 7 inputs and 4 outputs.");
  }
  const auto& g_in = inputs[0];
  const auto& mq_in = inputs[1];
  const auto& ms_in = inputs[2];
  const auto& beta_eff = inputs[3];
  if (g_in.ndim() != 2 || g_in.shape(0) <= 0 || g_in.shape(1) <= 0) {
    throw std::invalid_argument("ZipSRMuonLazyInt8Primitive expects non-empty 2D g_in.");
  }
  validate_numel_bounds(g_in.size(), "ZipSRMuonLazyInt8Primitive g_in");
  const auto exp_g = cfg.bf16_grad ? mlx::core::bfloat16 : mlx::core::float32;
  if (g_in.dtype() != exp_g) {
    throw std::invalid_argument("g_in dtype mismatch with ZipSRMuonLazyInt8Config.");
  }
  if (mq_in.dtype() != mlx::core::int8 || mq_in.shape() != g_in.shape()) {
    throw std::invalid_argument("mq_in must be int8 matching g_in shape.");
  }
  const int n_blk = (static_cast<int>(g_in.shape(1)) + 127) / 128;
  if (ms_in.dtype() != mlx::core::uint8 || ms_in.shape(0) != g_in.shape(0) ||
      ms_in.shape(1) != n_blk) {
    throw std::invalid_argument("ms_in must be uint8 (rows, ceil(cols/128)).");
  }
  if (cfg.d_out <= 0 || beta_eff.dtype() != mlx::core::float32 || beta_eff.ndim() != 1 ||
      beta_eff.shape(0) <= 0 ||
      static_cast<std::int64_t>(beta_eff.shape(0)) * cfg.d_out != g_in.shape(0)) {
    throw std::invalid_argument(
        "beta_eff must be float32[k_cur] with k_cur * d_out == g_in.shape(0).");
  }
  if (inputs[4].dtype() != mlx::core::uint32 || inputs[4].size() < 5u ||
      inputs[5].dtype() != mlx::core::float32 || inputs[5].size() < 2u ||
      inputs[6].dtype() != mlx::core::uint32 || inputs[6].size() < 2u) {
    throw std::invalid_argument("lazy muon dims/fparams/uparams dtype or size invalid.");
  }
  for (std::size_t k = 0u; k < kMuonLazyInt8InputCount; ++k) {
    (void)require_row_contiguous(inputs[k], "muon_lazy_int8_input");
  }
}

void validate_muon_lazy_idx_wb(
    const std::vector<mlx::core::array>& inputs,
    const std::vector<mlx::core::array>& outputs,
    const ZipSRMuonLazyIdxWbConfig& cfg) {
  if (inputs.size() != kMuonLazyIdxWbInputCount || outputs.size() != kMuonLazyIdxWbOutputCount) {
    throw std::invalid_argument("ZipSRMuonLazyIdxWbPrimitive expects 7 inputs and 1 output.");
  }
  const auto& p_3d = inputs[0];
  const auto& o_win = inputs[1];
  const auto& slot = inputs[2];
  const auto& d_wd = inputs[3];
  if (p_3d.ndim() != 3 || p_3d.shape(0) <= 0 || p_3d.shape(1) <= 0 || p_3d.shape(2) <= 0) {
    throw std::invalid_argument("p_3d must be non-empty 3D [E, D_out, D_in].");
  }
  validate_numel_bounds(p_3d.size(), "ZipSRMuonLazyIdxWbPrimitive p_3d");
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
  if (d_wd.dtype() != mlx::core::float32 || d_wd.ndim() != 1 || d_wd.shape(0) != p_3d.shape(0)) {
    throw std::invalid_argument("d_wd_catchup must be float32[E] matching p_3d.shape(0).");
  }
  if (cfg.win_count_e >= 0) {
    if (cfg.win_count_e == 0 || cfg.win_start_e < 0 ||
        static_cast<std::int64_t>(cfg.win_start_e) + cfg.win_count_e > p_3d.shape(0)) {
      throw std::invalid_argument("Invalid win_start_e/win_count_e for p_3d.");
    }
    if (inputs[4].dtype() != mlx::core::uint32 || inputs[4].size() < 5u) {
      throw std::invalid_argument("Windowed lazy muon wb dims must be uint32[5].");
    }
  }
  for (std::size_t k = 0u; k < kMuonLazyIdxWbInputCount; ++k) {
    (void)require_row_contiguous(inputs[k], "muon_lazy_wb_input");
  }
}

}  // namespace

void ZipSRMuonLazyInt8Primitive::eval_cpu(
    const std::vector<mlx::core::array>& inputs,
    std::vector<mlx::core::array>& outputs) {
  (void)inputs;
  (void)outputs;
  throw std::runtime_error("ZipSRMuonLazyInt8Primitive::eval_cpu is unimplemented.");
}

void ZipSRMuonLazyInt8Primitive::eval_gpu(
    const std::vector<mlx::core::array>& inputs,
    std::vector<mlx::core::array>& outputs) {
  // Phase 1: validate & donate/allocate strictly before encoder bind.
  validate_muon_lazy_int8(inputs, outputs, cfg_);
  release_non_owner_sibling_inputs(inputs, outputs);
  BufferDisjointnessIndex di(inputs);
  auto s = stream();
  auto& d = mlx::core::metal::device(s.device);
  std::array<mlx::core::array, 2> state_reads = {{
      donate_or_allocate_output(
          inputs, kMuonLazyInt8DonationMap[0].input_slot, outputs[0], s, d, &di),
      donate_or_allocate_output(
          inputs, kMuonLazyInt8DonationMap[1].input_slot, outputs[1], s, d, &di),
  }};
  outputs[2].set_data(mlx::core::allocator::malloc(outputs[2].nbytes()));
  outputs[3].set_data(mlx::core::allocator::malloc(outputs[3].nbytes()));

  // Phase 2: bind & dispatch only.
  auto* lib = load_zipsr_metal_library(d, resolve_ext_dir());
  const char* kname = cfg_.bf16_grad ? "zipsr_muon_int8_ue8m0_lazy_3d_bf16g"
                                     : "zipsr_muon_int8_ue8m0_lazy_3d_f32g";
  auto* kernel = get_cached_kernel(d, lib, kname);
  auto& enc = get_metal_command_encoder(d, s);
  enc.set_compute_pipeline_state(kernel);
  enc.set_input_array(inputs[0], 0);
  enc.set_input_array(state_reads[0], 1);
  enc.set_input_array(state_reads[1], 2);
  enc.set_input_array(inputs[3], 3);
  enc.set_output_array(outputs[0], 4);
  enc.set_output_array(outputs[1], 5);
  enc.set_output_array(outputs[2], 6);
  enc.set_output_array(outputs[3], 7);
  enc.set_input_array(inputs[4], 8);
  enc.set_input_array(inputs[5], 9);
  enc.set_input_array(inputs[6], 10);

  const std::size_t rows = static_cast<std::size_t>(inputs[0].shape(0));
  const std::size_t n_blk = (static_cast<std::size_t>(inputs[0].shape(1)) + 127u) / 128u;
  enc.dispatch_threadgroups(MTL::Size(n_blk, rows, 1), MTL::Size(kMuonThreadgroupSize, 1, 1));
}

bool ZipSRMuonLazyInt8Primitive::is_equivalent(const mlx::core::Primitive& other) const {
  const auto* o = dynamic_cast<const ZipSRMuonLazyInt8Primitive*>(&other);
  return o != nullptr && cfg_.bf16_grad == o->cfg_.bf16_grad && cfg_.d_out == o->cfg_.d_out;
}

std::vector<mlx::core::Shape> ZipSRMuonLazyInt8Primitive::output_shapes(
    const std::vector<mlx::core::array>& inputs) {
  if (inputs.size() != kMuonLazyInt8InputCount) {
    throw std::invalid_argument("ZipSRMuonLazyInt8Primitive::output_shapes expects 7 inputs.");
  }
  return {inputs[1].shape(), inputs[2].shape(), inputs[0].shape(), inputs[2].shape()};
}

void ZipSRMuonLazyIdxWbPrimitive::eval_cpu(
    const std::vector<mlx::core::array>& inputs,
    std::vector<mlx::core::array>& outputs) {
  (void)inputs;
  (void)outputs;
  throw std::runtime_error("ZipSRMuonLazyIdxWbPrimitive::eval_cpu is unimplemented.");
}

void ZipSRMuonLazyIdxWbPrimitive::eval_gpu(
    const std::vector<mlx::core::array>& inputs,
    std::vector<mlx::core::array>& outputs) {
  // Phase 1: validate & donate/allocate strictly before encoder bind.
  validate_muon_lazy_idx_wb(inputs, outputs, cfg_);
  release_non_owner_sibling_inputs(inputs, outputs);
  BufferDisjointnessIndex di(inputs);
  auto s = stream();
  auto& d = mlx::core::metal::device(s.device);
  mlx::core::array p_read = donate_or_allocate_output(
      inputs, kMuonLazyIdxWbDonationMap[0].input_slot, outputs[0], s, d, &di);
  const bool is_donated = (outputs[0].buffer().ptr() == p_read.buffer().ptr());
  const bool use_windowed = is_donated && cfg_.win_count_e > 0;

  // Phase 2: bind & dispatch only.
  auto* lib = load_zipsr_metal_library(d, resolve_ext_dir());
  const char* kname = use_windowed
      ? (cfg_.bf16_ortho ? "zipsr_muon_indexed_wb_lazy_win_bf16o"
                         : "zipsr_muon_indexed_wb_lazy_win_f32o")
      : (cfg_.bf16_ortho ? "zipsr_muon_indexed_wb_lazy_bf16o"
                         : "zipsr_muon_indexed_wb_lazy_f32o");
  auto* kernel = get_cached_kernel(d, lib, kname);
  auto& enc = get_metal_command_encoder(d, s);
  enc.set_compute_pipeline_state(kernel);
  enc.set_input_array(p_read, 0);
  enc.set_input_array(inputs[1], 1);
  enc.set_input_array(inputs[2], 2);
  enc.set_input_array(inputs[3], 3);
  enc.set_output_array(outputs[0], 4);
  enc.set_input_array(inputs[4], 5);
  enc.set_input_array(inputs[5], 6);
  enc.set_input_array(inputs[6], 7);

  const std::size_t mat_numel =
      static_cast<std::size_t>(inputs[0].shape(1)) * static_cast<std::size_t>(inputs[0].shape(2));
  const std::size_t numel =
      use_windowed ? (static_cast<std::size_t>(cfg_.win_count_e) * mat_numel) : inputs[0].size();
  const std::size_t tg = numel < 256u ? numel : 256u;
  enc.dispatch_threads(MTL::Size(numel, 1, 1), MTL::Size(tg, 1, 1));
}

bool ZipSRMuonLazyIdxWbPrimitive::is_equivalent(const mlx::core::Primitive& other) const {
  const auto* o = dynamic_cast<const ZipSRMuonLazyIdxWbPrimitive*>(&other);
  return o != nullptr && cfg_.bf16_ortho == o->cfg_.bf16_ortho &&
         cfg_.win_start_e == o->cfg_.win_start_e && cfg_.win_count_e == o->cfg_.win_count_e;
}

std::vector<mlx::core::Shape> ZipSRMuonLazyIdxWbPrimitive::output_shapes(
    const std::vector<mlx::core::array>& inputs) {
  return {inputs[0].shape()};
}

std::vector<mlx::core::array> zipsr_muon_int8_lazy_3d_step(
    const mlx::core::array& g_in,
    const mlx::core::array& mq_in,
    const mlx::core::array& ms_in,
    const mlx::core::array& beta_eff,
    const mlx::core::array& dims,
    const mlx::core::array& fparams,
    const mlx::core::array& uparams,
    const ZipSRMuonLazyInt8Config& cfg,
    mlx::core::StreamOrDevice s) {
  auto stream = mlx::core::to_stream(s);
  auto prim = std::make_shared<ZipSRMuonLazyInt8Primitive>(stream, cfg);
  std::vector<mlx::core::array> inputs = {
      ensure_row_contiguous(g_in, stream), ensure_row_contiguous(mq_in, stream),
      ensure_row_contiguous(ms_in, stream), ensure_row_contiguous(beta_eff, stream),
      ensure_row_contiguous(dims, stream), ensure_row_contiguous(fparams, stream),
      ensure_row_contiguous(uparams, stream),
  };
  std::vector<mlx::core::Dtype> out_dtypes = {
      mlx::core::int8, mlx::core::uint8, mlx::core::bfloat16, mlx::core::float32};
  return mlx::core::array::make_arrays(prim->output_shapes(inputs), out_dtypes, prim, inputs);
}

mlx::core::array zipsr_muon_indexed_writeback_lazy(
    const mlx::core::array& p_3d,
    const mlx::core::array& o_win,
    const mlx::core::array& expert_slot,
    const mlx::core::array& d_wd_catchup,
    const mlx::core::array& dims,
    const mlx::core::array& fparams,
    const mlx::core::array& uparams,
    const ZipSRMuonLazyIdxWbConfig& cfg,
    mlx::core::StreamOrDevice s) {
  auto stream = mlx::core::to_stream(s);
  auto prim = std::make_shared<ZipSRMuonLazyIdxWbPrimitive>(stream, cfg);
  std::vector<mlx::core::array> inputs = {
      ensure_row_contiguous(p_3d, stream), ensure_row_contiguous(o_win, stream),
      ensure_row_contiguous(expert_slot, stream), ensure_row_contiguous(d_wd_catchup, stream),
      ensure_row_contiguous(dims, stream), ensure_row_contiguous(fparams, stream),
      ensure_row_contiguous(uparams, stream),
  };
  auto outs = mlx::core::array::make_arrays(prim->output_shapes(inputs), {p_3d.dtype()}, prim, inputs);
  return outs[0];
}

}  // namespace zipsr_mlx
