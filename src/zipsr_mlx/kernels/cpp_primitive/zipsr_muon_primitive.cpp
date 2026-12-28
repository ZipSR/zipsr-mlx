// Copyright 2026 A2O Labs (Apache-2.0).
// C++26 MLX Primitive implementations for ZipSR-Muon (Kernel 2 & Kernel 4)
// with zero-size / UINT32_MAX bounds checks and cached Metal PSOs.

#include "zipsr_muon_primitive.hpp"
#include "zipsr_metal_library.hpp"

#include <array>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "mlx/allocator.h"
#include "mlx/backend/metal/device.h"

static_assert(__cplusplus > 202002L, "C++26 / c++2c dialect flag required");

namespace zipsr_mlx {

namespace {

void validate_muon_int8_inputs(
    const std::vector<mlx::core::array>& inputs,
    const std::vector<mlx::core::array>& outputs,
    const ZipSRMuonInt8Config& cfg) {
  const std::size_t exp_outs = cfg.return_norm_sq ? 4u : kMuonOutputCount;
  if (inputs.size() != kMuonInputCount || outputs.size() != exp_outs) {
    throw std::invalid_argument("ZipSRMuonInt8Primitive input/output arity mismatch.");
  }
  const auto& g_in = inputs[0];
  const auto& mq_in = inputs[1];
  const auto& ms_in = inputs[2];
  if (g_in.ndim() != 2 || g_in.shape(0) <= 0 || g_in.shape(1) <= 0) {
    throw std::invalid_argument("ZipSRMuonInt8Primitive expects non-empty 2D g_in.");
  }
  validate_numel_bounds(g_in.size(), "ZipSRMuonInt8Primitive g_in");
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
  if (inputs[3].dtype() != mlx::core::uint32 || inputs[3].size() < 3u ||
      inputs[4].dtype() != mlx::core::float32 || inputs[4].size() < 2u ||
      inputs[5].dtype() != mlx::core::uint32 || inputs[5].size() < 2u) {
    throw std::invalid_argument("muon dims/fparams/uparams dtype or size invalid.");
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
  validate_numel_bounds(p_in.size(), "ZipSRMuonWritebackPrimitive p_in");
  if (p_in.dtype() != mlx::core::uint16 && p_in.dtype() != mlx::core::bfloat16) {
    throw std::invalid_argument("p_in must have dtype uint16 or bfloat16.");
  }
  const auto expected_o = cfg.bf16_ortho ? mlx::core::bfloat16 : mlx::core::float32;
  if (o_in.dtype() != expected_o || o_in.size() != p_in.size() || o_in.shape() != p_in.shape()) {
    throw std::invalid_argument("o_in dtype/shape mismatch with ZipSRMuonWbConfig.");
  }
  if (inputs[2].dtype() != mlx::core::uint32 || inputs[2].size() < 1u ||
      inputs[3].dtype() != mlx::core::float32 || inputs[3].size() < 2u ||
      inputs[4].dtype() != mlx::core::uint32 || inputs[4].size() < 6u) {
    throw std::invalid_argument("muon wb dims/fparams/uparams dtype or size invalid.");
  }
  for (std::size_t k = 0u; k < kMuonWbInputCount; ++k) {
    (void)require_row_contiguous(inputs[k], "muon_wb_input");
  }
}

}  // namespace

void ZipSRMuonInt8Primitive::eval_cpu(
    const std::vector<mlx::core::array>& inputs,
    std::vector<mlx::core::array>& outputs) {
  (void)inputs;
  (void)outputs;
  throw std::runtime_error(
      "ZipSRMuonInt8Primitive::eval_cpu is unimplemented; use core oracle on CPU.");
}

void ZipSRMuonInt8Primitive::eval_gpu(
    const std::vector<mlx::core::array>& inputs,
    std::vector<mlx::core::array>& outputs) {
  // Phase 1: validate, donate/allocate all slots strictly before any encoder bind.
  validate_muon_int8_inputs(inputs, outputs, cfg_);
  release_non_owner_sibling_inputs(inputs, outputs);
  BufferDisjointnessIndex di(inputs);
  auto s = stream();
  auto& d = mlx::core::metal::device(s.device);
  std::array<mlx::core::array, 2> state_reads = {{
      donate_or_allocate_output(inputs, kMuonDonationMap[0].input_slot, outputs[0], s, d, &di),
      donate_or_allocate_output(inputs, kMuonDonationMap[1].input_slot, outputs[1], s, d, &di),
  }};
  outputs[2].set_data(mlx::core::allocator::malloc(outputs[2].nbytes()));
  if (cfg_.return_norm_sq) {
    outputs[3].set_data(mlx::core::allocator::malloc(outputs[3].nbytes()));
  }
  const auto& g_read = require_row_contiguous(inputs[0], "muon_g_in");
  const auto& dims_read = require_row_contiguous(inputs[3], "muon_dims");
  const auto& fparams_read = require_row_contiguous(inputs[4], "muon_fparams");
  const auto& uparams_read = require_row_contiguous(inputs[5], "muon_uparams");

  // Phase 2: bind & dispatch only.
  auto* lib = load_zipsr_metal_library(d, resolve_ext_dir());
  const char* kname = cfg_.return_norm_sq
      ? (cfg_.bf16_grad ? "zipsr_muon_int8_ue8m0_norm_bf16g" : "zipsr_muon_int8_ue8m0_norm_f32g")
      : (cfg_.bf16_grad ? "zipsr_muon_int8_ue8m0_packed_bf16g" : "zipsr_muon_int8_ue8m0_packed_f32g");
  auto* kernel = get_cached_kernel(d, lib, kname);
  auto& enc = mlx::core::metal::get_command_encoder(s);
  enc.set_compute_pipeline_state(kernel);
  enc.set_input_array(g_read, 0);
  enc.set_input_array(state_reads[0], 1);
  enc.set_input_array(state_reads[1], 2);
  enc.set_output_array(outputs[0], 3);
  enc.set_output_array(outputs[1], 4);
  enc.set_output_array(outputs[2], 5);
  if (cfg_.return_norm_sq) {
    enc.set_output_array(outputs[3], 6);
    enc.set_input_array(dims_read, 7);
    enc.set_input_array(fparams_read, 8);
    enc.set_input_array(uparams_read, 9);
  } else {
    enc.set_input_array(dims_read, 6);
    enc.set_input_array(fparams_read, 7);
    enc.set_input_array(uparams_read, 8);
  }

  const std::size_t rows = static_cast<std::size_t>(inputs[0].shape(0));
  const std::size_t n_blk = (static_cast<std::size_t>(inputs[0].shape(1)) + 127u) / 128u;
  enc.dispatch_threadgroups(MTL::Size(n_blk, rows, 1), MTL::Size(kMuonThreadgroupSize, 1, 1));
}

bool ZipSRMuonInt8Primitive::is_equivalent(const mlx::core::Primitive& other) const {
  const auto* o = dynamic_cast<const ZipSRMuonInt8Primitive*>(&other);
  return o != nullptr && cfg_.bf16_grad == o->cfg_.bf16_grad &&
         cfg_.return_norm_sq == o->cfg_.return_norm_sq;
}

std::vector<mlx::core::Shape> ZipSRMuonInt8Primitive::output_shapes(
    const std::vector<mlx::core::array>& inputs) {
  if (inputs.size() != kMuonInputCount) {
    throw std::invalid_argument("ZipSRMuonInt8Primitive::output_shapes expects 6 inputs.");
  }
  if (cfg_.return_norm_sq) {
    return {inputs[1].shape(), inputs[2].shape(), inputs[0].shape(), inputs[2].shape()};
  }
  return {inputs[1].shape(), inputs[2].shape(), inputs[0].shape()};
}

void ZipSRMuonWritebackPrimitive::eval_cpu(
    const std::vector<mlx::core::array>& inputs,
    std::vector<mlx::core::array>& outputs) {
  (void)inputs;
  (void)outputs;
  throw std::runtime_error(
      "ZipSRMuonWritebackPrimitive::eval_cpu is unimplemented; use core oracle on CPU.");
}

void ZipSRMuonWritebackPrimitive::eval_gpu(
    const std::vector<mlx::core::array>& inputs,
    std::vector<mlx::core::array>& outputs) {
  // Phase 1: validate, donate/allocate p_out strictly before any encoder bind.
  validate_muon_wb_inputs(inputs, outputs, cfg_);
  release_non_owner_sibling_inputs(inputs, outputs);
  BufferDisjointnessIndex di(inputs);
  auto s = stream();
  auto& d = mlx::core::metal::device(s.device);
  mlx::core::array p_read = donate_or_allocate_output(inputs, 0u, outputs[0], s, d, &di);
  const auto& o_read = require_row_contiguous(inputs[1], "muon_o_in");
  const auto& dims_read = require_row_contiguous(inputs[2], "muon_wb_dims");
  const auto& fparams_read = require_row_contiguous(inputs[3], "muon_wb_fparams");
  const auto& uparams_read = require_row_contiguous(inputs[4], "muon_wb_uparams");

  // Phase 2: bind & dispatch only.
  auto* lib = load_zipsr_metal_library(d, resolve_ext_dir());
  const char* kname = cfg_.bf16_ortho ? "zipsr_muon_bf16_sr_wb_packed_bf16o"
                                      : "zipsr_muon_bf16_sr_wb_packed_f32o";
  auto* kernel = get_cached_kernel(d, lib, kname);
  auto& enc = mlx::core::metal::get_command_encoder(s);
  enc.set_compute_pipeline_state(kernel);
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
  std::vector<mlx::core::Dtype> out_dtypes = cfg.return_norm_sq
      ? std::vector<mlx::core::Dtype>{mlx::core::int8, mlx::core::uint8, mlx::core::bfloat16, mlx::core::float32}
      : std::vector<mlx::core::Dtype>{mlx::core::int8, mlx::core::uint8, mlx::core::uint16};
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
  auto outs = mlx::core::array::make_arrays(out_shapes, {p_in.dtype()}, prim, inputs);
  return outs[0];
}

}  // namespace zipsr_mlx
