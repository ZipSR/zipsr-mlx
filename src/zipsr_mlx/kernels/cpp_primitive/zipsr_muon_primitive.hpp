// Copyright 2026 A2O Labs (Apache-2.0).
// C++26 MLX Primitive declarations for ZipSR-Muon (Kernel 2 INT8-UE8M0 & Kernel 4 BF16-SR).

#pragma once

#include <vector>

#include "mlx/array.h"
#include "mlx/primitives.h"
#include "mlx/stream.h"
#include "mlx/utils.h"
#include "zipsr_primitive_common.hpp"

namespace zipsr_mlx {

struct ZipSRMuonInt8Config {
  bool bf16_grad = false;
  bool return_norm_sq = false;
};

struct ZipSRMuonWbConfig {
  bool bf16_ortho = false;
};

class ZipSRMuonInt8Primitive : public mlx::core::Primitive {
 public:
  ZipSRMuonInt8Primitive(mlx::core::Stream stream, ZipSRMuonInt8Config cfg)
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
  const char* name() const override { return "ZipSRMuonInt8Primitive"; }

 private:
  ZipSRMuonInt8Config cfg_;
};

class ZipSRMuonWritebackPrimitive : public mlx::core::Primitive {
 public:
  ZipSRMuonWritebackPrimitive(mlx::core::Stream stream, ZipSRMuonWbConfig cfg)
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
  const char* name() const override { return "ZipSRMuonWritebackPrimitive"; }

 private:
  ZipSRMuonWbConfig cfg_;
};

std::vector<mlx::core::array> zipsr_muon_int8_step(
    const mlx::core::array& g_in,
    const mlx::core::array& mq_in,
    const mlx::core::array& ms_in,
    const mlx::core::array& dims,
    const mlx::core::array& fparams,
    const mlx::core::array& uparams,
    const ZipSRMuonInt8Config& cfg = {},
    mlx::core::StreamOrDevice s = {});

mlx::core::array zipsr_muon_writeback(
    const mlx::core::array& p_in,
    const mlx::core::array& o_in,
    const mlx::core::array& dims,
    const mlx::core::array& fparams,
    const mlx::core::array& uparams,
    const ZipSRMuonWbConfig& cfg = {},
    mlx::core::StreamOrDevice s = {});

}  // namespace zipsr_mlx
