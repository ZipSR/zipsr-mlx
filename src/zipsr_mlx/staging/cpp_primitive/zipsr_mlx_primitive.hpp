// Copyright 2026 A2O Labs (Apache-2.0).
// Minimal C++ MLX Primitive skeleton solving ml-explore/mlx#2547 CoW doubling.
// Directly checks is_donatable() and calls copy_shared_buffer() inside eval_gpu()
// for zero-CoW in-place parameter and optimizer-state updates on Apple Unified Memory.

#pragma once

#include <cstdint>
#include <vector>

#include "mlx/array.h"
#include "mlx/primitives.h"
#include "mlx/stream.h"

namespace zipsr_mlx {

struct StepHyperParams {
  float lr = 1e-3f;
  float beta1 = 0.9f;
  float beta2 = 0.999f;
  float eps = 1e-8f;
  float weight_decay = 0.0f;
  float inv_bc1 = 1.0f;
  float inv_sqrt_bc2 = 1.0f;
  float one_m_beta1 = 0.1f;
  float one_m_beta2 = 0.001f;
  float lr_wd_host = 0.0f;
  uint32_t seed_lo = 0u;
  uint32_t seed_hi = 0u;
  uint32_t step_lo = 1u;
  uint32_t step_hi = 0u;
  uint32_t is_first = 1u;
  uint32_t use_cautious = 1u;
  uint32_t m_nf4_sr = 0u;
  uint32_t n_rounds = 7u;
};

class ZipSRInplaceStepPrimitive : public mlx::core::Primitive {
 public:
  ZipSRInplaceStepPrimitive(mlx::core::Stream stream, StepHyperParams hp)
      : mlx::core::Primitive(stream), hp_(hp) {}

  void eval_cpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override;

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override;

  bool is_equivalent(const mlx::core::Primitive& other) const override;

  const char* name() const override { return "ZipSRInplaceStepPrimitive"; }

 private:
  StepHyperParams hp_;
};

// Launches the donated in-place ZipSR step returning (p, m_q, m_scale, v_q, v_scale).
// Inputs: (p_bf16, g_f32, m_q_packed, m_scale, v_q_packed, v_scale)
std::vector<mlx::core::array> zipsr_inplace_step(
    const mlx::core::array& p_bf16,
    const mlx::core::array& g_f32,
    const mlx::core::array& m_q_packed,
    const mlx::core::array& m_scale,
    const mlx::core::array& v_q_packed,
    const mlx::core::array& v_scale,
    const StepHyperParams& hp,
    mlx::core::StreamOrDevice s = {});

}  // namespace zipsr_mlx
