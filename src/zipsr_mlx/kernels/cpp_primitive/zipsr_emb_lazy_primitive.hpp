// Copyright 2026 A2O Labs (Apache-2.0).
// C++26 MLX Primitive declaration for Mode B lazy_row_v_int8_m (1D/2D dynamic grid & flush).

#pragma once

#include <cstddef>
#include <vector>

#include "mlx/array.h"
#include "mlx/primitives.h"
#include "mlx/stream.h"
#include "mlx/utils.h"
#include "zipsr_primitive_common.hpp"

namespace zipsr_mlx {

inline constexpr std::size_t kEmbLazyInputCount = 13u;
inline constexpr std::size_t kEmbLazyFlushInputCount = 11u;
inline constexpr std::size_t kEmbLazyOutputCount = 5u;

struct ZipSREmbLazyConfig {
  bool bf16_grad = false;
  bool flush_only = false;
  int force_grid_mode = 0;  // 0=auto (U<512 && cols>=2048 -> 2D), 1=1D, 2=2D
};

inline constexpr std::array<DonationPair, kEmbLazyOutputCount> kEmbLazyDonationMap = {{
    {0u, 0u},  // p_in         -> p_out
    {3u, 1u},  // v_row_in     -> v_row_out
    {4u, 2u},  // m_q_in       -> m_q_out
    {5u, 3u},  // m_sc_in      -> m_sc_out
    {6u, 4u},  // last_step_in -> last_step_out
}};

inline constexpr std::array<DonationPair, kEmbLazyOutputCount> kEmbLazyFlushDonationMap = {{
    {0u, 0u},  // p_in         -> p_out
    {1u, 1u},  // v_row_in     -> v_row_out
    {2u, 2u},  // m_q_in       -> m_q_out
    {3u, 3u},  // m_sc_in      -> m_sc_out
    {4u, 4u},  // last_step_in -> last_step_out
}};

class ZipSREmbRowvLazyPrimitive : public mlx::core::Primitive {
 public:
  ZipSREmbRowvLazyPrimitive(mlx::core::Stream stream, ZipSREmbLazyConfig cfg)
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
  const char* name() const override { return "ZipSREmbRowvLazyPrimitive"; }
  const ZipSREmbLazyConfig& config() const noexcept { return cfg_; }

 private:
  ZipSREmbLazyConfig cfg_;
};

std::vector<mlx::core::array> zipsr_emb_rowv_lazy_step(
    const mlx::core::array& p_bf16,
    const mlx::core::array& g_uniq,
    const mlx::core::array& uniq_ids,
    const mlx::core::array& v_row,
    const mlx::core::array& m_q_i8,
    const mlx::core::array& m_scale_i8,
    const mlx::core::array& last_step,
    const mlx::core::array& d_wd_tbl,
    const mlx::core::array& alpha_tbl,
    const mlx::core::array& b1_tbl,
    const mlx::core::array& b2_tbl,
    const mlx::core::array& dims_u,
    const mlx::core::array& fparams,
    const ZipSREmbLazyConfig& cfg = {},
    mlx::core::StreamOrDevice s = {});

std::vector<mlx::core::array> zipsr_emb_rowv_lazy_flush(
    const mlx::core::array& p_bf16,
    const mlx::core::array& v_row,
    const mlx::core::array& m_q_i8,
    const mlx::core::array& m_scale_i8,
    const mlx::core::array& last_step,
    const mlx::core::array& d_wd_tbl,
    const mlx::core::array& alpha_tbl,
    const mlx::core::array& b1_tbl,
    const mlx::core::array& b2_tbl,
    const mlx::core::array& dims_u,
    const mlx::core::array& fparams,
    mlx::core::StreamOrDevice s = {});

}  // namespace zipsr_mlx
