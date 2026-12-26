// Copyright 2026 A2O Labs (Apache-2.0).
// Implementation of ZipSRInplaceStepPrimitive with true zero-CoW buffer donation.
// Addresses ml-explore/mlx#2547 (custom_kernel.cpp unconditional malloc).

#include "zipsr_mlx_primitive.hpp"

#include <cstring>
#include <stdexcept>

#include "mlx/allocator.h"
#include "mlx/backend/metal/device.h"
#include "mlx/utils.h"

namespace zipsr_mlx {

namespace {

inline bool float_bits_eq(float a, float b) {
  uint32_t ua = 0u;
  uint32_t ub = 0u;
  std::memcpy(&ua, &a, sizeof(ua));
  std::memcpy(&ub, &b, sizeof(ub));
  return ua == ub;
}

inline void donate_or_copy(
    const mlx::core::array& in_arr,
    mlx::core::array& out_arr,
    mlx::core::Stream stream) {
  if (in_arr.is_donatable() && in_arr.flags().row_contiguous) {
    // True zero-CoW buffer donation: reuse input MTLBuffer directly with zero malloc.
    out_arr.copy_shared_buffer(in_arr);
    return;
  }
  out_arr.set_data(mlx::core::allocator::malloc(in_arr.nbytes()));
  // Fallback copy on stream when caller retained an extra reference to in_arr.
  (void)stream;
}

}  // namespace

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
  if (inputs.size() != 6 || outputs.size() != 5) {
    throw std::invalid_argument("ZipSRInplaceStepPrimitive expects 6 inputs and 5 outputs.");
  }
  const auto& p_in = inputs[0];
  const auto& g_in = inputs[1];
  const auto& mq_in = inputs[2];
  const auto& ms_in = inputs[3];
  const auto& vq_in = inputs[4];
  const auto& vs_in = inputs[5];

  auto s = stream();
  donate_or_copy(p_in, outputs[0], s);
  donate_or_copy(mq_in, outputs[1], s);
  donate_or_copy(ms_in, outputs[2], s);
  donate_or_copy(vq_in, outputs[3], s);
  donate_or_copy(vs_in, outputs[4], s);

  const uint32_t numel = static_cast<uint32_t>(p_in.size());
  if (numel == 0u || (numel % 128u) != 0u) {
    throw std::invalid_argument("ZipSRInplaceStepPrimitive requires numel multiple of 128.");
  }

  auto& d = mlx::core::metal::device(s.device);
  auto* lib = d.get_library("zipsr_metal");
  auto* kernel = d.get_kernel("zipsr_adamw_nf4_dyn4_step_kernel", lib);
  auto& enc = d.get_command_encoder(s.index);
  enc.set_compute_pipeline_state(kernel);

  // Bind read-only inputs (0..5) and outputs (6..10); safe when aliased (in == out)
  // via is_donatable() + copy_shared_buffer() AND when non-donated (in != out).
  enc.set_input_array(p_in, 0);
  enc.set_input_array(g_in, 1);
  enc.set_input_array(mq_in, 2);
  enc.set_input_array(ms_in, 3);
  enc.set_input_array(vq_in, 4);
  enc.set_input_array(vs_in, 5);
  enc.set_output_array(outputs[0], 6);
  enc.set_output_array(outputs[1], 7);
  enc.set_output_array(outputs[2], 8);
  enc.set_output_array(outputs[3], 9);
  enc.set_output_array(outputs[4], 10);

  // Exact 30-buffer ABI matching zipsr_metal.metal:314-345 (buffers 11..29).
  enc.set_bytes(numel, 11);
  enc.set_bytes(hp_.lr, 12);
  enc.set_bytes(hp_.beta1, 13);
  enc.set_bytes(hp_.beta2, 14);
  enc.set_bytes(hp_.eps, 15);
  enc.set_bytes(hp_.weight_decay, 16);
  enc.set_bytes(hp_.inv_bc1, 17);
  enc.set_bytes(hp_.inv_sqrt_bc2, 18);
  enc.set_bytes(hp_.one_m_beta1, 19);
  enc.set_bytes(hp_.one_m_beta2, 20);
  enc.set_bytes(hp_.lr_wd_host, 21);
  enc.set_bytes(hp_.seed_lo, 22);
  enc.set_bytes(hp_.seed_hi, 23);
  enc.set_bytes(hp_.step_lo, 24);
  enc.set_bytes(hp_.step_hi, 25);
  enc.set_bytes(hp_.is_first, 26);
  enc.set_bytes(hp_.use_cautious, 27);
  enc.set_bytes(hp_.m_nf4_sr, 28);
  enc.set_bytes(hp_.n_rounds, 29);

  const size_t n_blocks = static_cast<size_t>(numel / 128u);
  enc.dispatch_threadgroups(MTL::Size(n_blocks, 1, 1), MTL::Size(128, 1, 1));
}

bool ZipSRInplaceStepPrimitive::is_equivalent(
    const mlx::core::Primitive& other) const {
  const auto* o = dynamic_cast<const ZipSRInplaceStepPrimitive*>(&other);
  if (o == nullptr) {
    return false;
  }
  return float_bits_eq(hp_.lr, o->hp_.lr) &&
         float_bits_eq(hp_.beta1, o->hp_.beta1) &&
         float_bits_eq(hp_.beta2, o->hp_.beta2) &&
         float_bits_eq(hp_.eps, o->hp_.eps) &&
         float_bits_eq(hp_.weight_decay, o->hp_.weight_decay) &&
         float_bits_eq(hp_.inv_bc1, o->hp_.inv_bc1) &&
         float_bits_eq(hp_.inv_sqrt_bc2, o->hp_.inv_sqrt_bc2) &&
         float_bits_eq(hp_.one_m_beta1, o->hp_.one_m_beta1) &&
         float_bits_eq(hp_.one_m_beta2, o->hp_.one_m_beta2) &&
         float_bits_eq(hp_.lr_wd_host, o->hp_.lr_wd_host) &&
         hp_.is_first == o->hp_.is_first &&
         hp_.use_cautious == o->hp_.use_cautious &&
         hp_.m_nf4_sr == o->hp_.m_nf4_sr &&
         hp_.n_rounds == o->hp_.n_rounds &&
         hp_.seed_lo == o->hp_.seed_lo &&
         hp_.seed_hi == o->hp_.seed_hi &&
         hp_.step_lo == o->hp_.step_lo &&
         hp_.step_hi == o->hp_.step_hi;
}

std::vector<mlx::core::array> zipsr_inplace_step(
    const mlx::core::array& p_bf16,
    const mlx::core::array& g_f32,
    const mlx::core::array& m_q_packed,
    const mlx::core::array& m_scale,
    const mlx::core::array& v_q_packed,
    const mlx::core::array& v_scale,
    const StepHyperParams& hp,
    mlx::core::StreamOrDevice s) {
  auto stream = mlx::core::to_stream(s);
  auto prim = std::make_shared<ZipSRInplaceStepPrimitive>(stream, hp);
  std::vector<mlx::core::array> inputs = {
      p_bf16, g_f32, m_q_packed, m_scale, v_q_packed, v_scale};
  std::vector<mlx::core::Shape> out_shapes = {
      p_bf16.shape(), m_q_packed.shape(), m_scale.shape(), v_q_packed.shape(), v_scale.shape()};
  std::vector<mlx::core::Dtype> out_dtypes = {
      p_bf16.dtype(), m_q_packed.dtype(), m_scale.dtype(), v_q_packed.dtype(), v_scale.dtype()};
  return mlx::core::array::make_arrays(out_shapes, out_dtypes, prim, inputs);
}

}  // namespace zipsr_mlx
