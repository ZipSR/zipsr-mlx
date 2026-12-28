// Copyright 2026 A2O Labs (Apache-2.0).
// C++26 MLX Primitive declarations for 3D MoE lazy decay (K2 lazy & indexed writeback lazy).

#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "mlx/array.h"
#include "mlx/primitives.h"
#include "mlx/stream.h"
#include "mlx/utils.h"
#include "zipsr_primitive_common.hpp"

namespace zipsr_mlx {

inline constexpr std::size_t kMuonLazyInt8InputCount = 7u;
inline constexpr std::size_t kMuonLazyInt8OutputCount = 4u;
inline constexpr std::size_t kMuonLazyIdxWbInputCount = 7u;
inline constexpr std::size_t kMuonLazyIdxWbOutputCount = 1u;

inline constexpr std::array<DonationPair, 2> kMuonLazyInt8DonationMap = {{
    {1u, 0u},  // mq_in -> mq_out
    {2u, 1u},  // ms_in -> ms_out
}};

inline constexpr std::array<DonationPair, 1> kMuonLazyIdxWbDonationMap = {{
    {0u, 0u},  // p_3d_in -> p_3d_out
}};

struct ZipSRMuonLazyInt8Config {
  bool bf16_grad = false;
  int d_out = 0;
};

struct ZipSRMuonLazyIdxWbConfig {
  bool bf16_ortho = false;
  int win_start_e = 0;
  int win_count_e = -1;
};

class ZipSRMuonLazyInt8Primitive : public mlx::core::Primitive {
 public:
  ZipSRMuonLazyInt8Primitive(mlx::core::Stream stream, ZipSRMuonLazyInt8Config cfg)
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
  const char* name() const override { return "ZipSRMuonLazyInt8Primitive"; }

 private:
  ZipSRMuonLazyInt8Config cfg_;
};

class ZipSRMuonLazyIdxWbPrimitive : public mlx::core::Primitive {
 public:
  ZipSRMuonLazyIdxWbPrimitive(mlx::core::Stream stream, ZipSRMuonLazyIdxWbConfig cfg)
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
  const char* name() const override { return "ZipSRMuonLazyIdxWbPrimitive"; }

 private:
  ZipSRMuonLazyIdxWbConfig cfg_;
};

std::vector<mlx::core::array> zipsr_muon_int8_lazy_3d_step(
    const mlx::core::array& g_in,
    const mlx::core::array& mq_in,
    const mlx::core::array& ms_in,
    const mlx::core::array& beta_eff,
    const mlx::core::array& dims,
    const mlx::core::array& fparams,
    const mlx::core::array& uparams,
    const ZipSRMuonLazyInt8Config& cfg = {},
    mlx::core::StreamOrDevice s = {});

mlx::core::array zipsr_muon_indexed_writeback_lazy(
    const mlx::core::array& p_3d,
    const mlx::core::array& o_win,
    const mlx::core::array& expert_slot,
    const mlx::core::array& d_wd_catchup,
    const mlx::core::array& dims,
    const mlx::core::array& fparams,
    const mlx::core::array& uparams,
    const ZipSRMuonLazyIdxWbConfig& cfg = {},
    mlx::core::StreamOrDevice s = {});

}  // namespace zipsr_mlx
