// Copyright 2026 A2O Labs (Apache-2.0).
// C++26 MLX Primitive declarations for ZipSRMuonIndexedWriteback and ZipSRBf16Syrk.

#pragma once

#include <cstddef>
#include <vector>

#include "mlx/array.h"
#include "mlx/primitives.h"
#include "mlx/stream.h"
#include "mlx/utils.h"
#include "zipsr_primitive_common.hpp"

namespace zipsr_mlx {

inline constexpr std::size_t kMuonIdxWbInputCount = 6u;
inline constexpr std::size_t kMuonIdxWbOutputCount = 1u;

struct ZipSRMuonIdxWbConfig {
  bool bf16_ortho = false;
  int win_start_e = 0;
  int win_count_e = -1;
};

struct ZipSRBf16SyrkConfig {
  bool tall = false;
};

class ZipSRMuonIndexedWritebackPrimitive : public mlx::core::Primitive {
 public:
  ZipSRMuonIndexedWritebackPrimitive(mlx::core::Stream stream, ZipSRMuonIdxWbConfig cfg)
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
  const char* name() const override { return "ZipSRMuonIndexedWritebackPrimitive"; }

 private:
  ZipSRMuonIdxWbConfig cfg_;
};

class ZipSRBf16SyrkPrimitive : public mlx::core::Primitive {
 public:
  ZipSRBf16SyrkPrimitive(mlx::core::Stream stream, ZipSRBf16SyrkConfig cfg)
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
  const char* name() const override { return "ZipSRBf16SyrkPrimitive"; }

 private:
  ZipSRBf16SyrkConfig cfg_;
};

mlx::core::array zipsr_muon_indexed_writeback(
    const mlx::core::array& p_3d,
    const mlx::core::array& o_win,
    const mlx::core::array& expert_slot,
    const mlx::core::array& dims,
    const mlx::core::array& fparams,
    const mlx::core::array& uparams,
    const ZipSRMuonIdxWbConfig& cfg = {},
    mlx::core::StreamOrDevice s = {});

int metal_architecture_gen();

mlx::core::array zipsr_bf16_syrk(
    const mlx::core::array& x_in,
    const mlx::core::array& dims,
    const ZipSRBf16SyrkConfig& cfg = {},
    mlx::core::StreamOrDevice s = {});

}  // namespace zipsr_mlx
