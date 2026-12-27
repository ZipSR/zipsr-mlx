// Copyright 2026 A2O Labs (Apache-2.0).
// C++26 MLX Primitive header for Mode A dense emb_rowv (cold-row early-exit)
// updates on Apple Silicon. Zero nanobind header leakage.

#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "mlx/array.h"
#include "mlx/primitives.h"
#include "mlx/stream.h"
#include "mlx/utils.h"
#include "zipsr_mlx_primitive.hpp"

namespace zipsr_mlx {

// Static compile-time configuration ONLY (preserves mx.compile cache hits).
struct ZipSREmbRowvConfig {
  bool bf16_grad = false;
};

inline constexpr std::size_t kEmbRowvInputCount = 8u;
inline constexpr std::size_t kEmbRowvOutputCount = 4u;
inline constexpr std::size_t kEmbRowvThreadgroupSize = 64u;

inline constexpr std::array<DonationPair, kEmbRowvOutputCount> kEmbRowvDonationMap = {{
    {0u, 0u},  // p_in     -> p_out
    {2u, 1u},  // v_row_in -> v_row_out
    {3u, 2u},  // m_q_in   -> m_q_out
    {4u, 3u},  // m_sc_in  -> m_sc_out
}};

class ZipSREmbRowvDensePrimitive : public mlx::core::Primitive {
 public:
  ZipSREmbRowvDensePrimitive(mlx::core::Stream stream, ZipSREmbRowvConfig cfg)
      : mlx::core::Primitive(stream), cfg_(cfg) {}

  void eval_cpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override;

  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override;

  bool is_equivalent(const mlx::core::Primitive& other) const override;

  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override;

  const char* name() const override { return "ZipSREmbRowvDensePrimitive"; }

  const ZipSREmbRowvConfig& config() const noexcept { return cfg_; }

 private:
  ZipSREmbRowvConfig cfg_;
};

std::vector<mlx::core::array> zipsr_emb_rowv_dense_step(
    const mlx::core::array& p_bf16,
    const mlx::core::array& g_in,
    const mlx::core::array& v_row,
    const mlx::core::array& m_q_i8,
    const mlx::core::array& m_scale_i8,
    const mlx::core::array& dims_seed_flags,
    const mlx::core::array& fparams,
    const mlx::core::array& step_u,
    const ZipSREmbRowvConfig& cfg = {},
    mlx::core::StreamOrDevice s = {});

}  // namespace zipsr_mlx
