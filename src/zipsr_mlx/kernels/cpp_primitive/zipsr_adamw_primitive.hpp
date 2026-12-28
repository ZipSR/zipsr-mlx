// Copyright 2026 A2O Labs (Apache-2.0).
// C++26 MLX Primitive declarations for ZipSR-AdamW (Kernel 3/3v) single & K=16 batch dispatch.

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "mlx/array.h"
#include "mlx/primitives.h"
#include "mlx/stream.h"
#include "mlx/utils.h"
#include "zipsr_primitive_common.hpp"

namespace MTL {
class ComputePipelineState;
class Library;
}

namespace mlx::core::metal {
class Device;
class CommandEncoder;
}

namespace zipsr_mlx {

struct ZipSRStaticConfig {
  bool bf16_grad = false;
  uint32_t use_cautious = 1u;
  uint32_t m_nf4_sr = 0u;
  uint32_t n_rounds = 7u;
};

struct PreparedAdamWLeaf {
  std::array<mlx::core::array, kAdamWOutputCount> state_reads;
  const mlx::core::array* g_read = nullptr;
  const mlx::core::array* dims_read = nullptr;
  const mlx::core::array* fparams_read = nullptr;
  const mlx::core::array* step_u_read = nullptr;
  std::size_t n_blocks = 0u;
  bool use_vec4 = false;
};

std::size_t select_vec4_tg_size(std::size_t n_blocks) noexcept;

void validate_adamw_eval_inputs(
    const std::vector<mlx::core::array>& inputs,
    std::size_t in_base,
    const std::vector<mlx::core::array>& outputs,
    std::size_t out_base,
    const ZipSRStaticConfig& cfg);

PreparedAdamWLeaf prepare_adamw_leaf_buffers(
    const std::vector<mlx::core::array>& inputs,
    std::size_t in_base,
    std::vector<mlx::core::array>& outputs,
    std::size_t out_base,
    const mlx::core::Stream& s,
    mlx::core::metal::Device& d,
    const BufferDisjointnessIndex* disjoint_index = nullptr);

void bind_and_dispatch_adamw_leaf(
    const PreparedAdamWLeaf& leaf,
    std::vector<mlx::core::array>& outputs,
    std::size_t out_base,
    const ZipSRStaticConfig& cfg,
    mlx::core::metal::Device& d,
    mlx::core::metal::CommandEncoder& enc,
    MTL::Library* lib,
    MTL::ComputePipelineState** last_pso = nullptr);

void encode_single_adamw_leaf(
    const std::vector<mlx::core::array>& inputs,
    std::size_t in_base,
    std::vector<mlx::core::array>& outputs,
    std::size_t out_base,
    const ZipSRStaticConfig& cfg,
    const mlx::core::Stream& s,
    mlx::core::metal::Device& d,
    mlx::core::metal::CommandEncoder& enc,
    MTL::Library* lib,
    const BufferDisjointnessIndex* disjoint_index = nullptr,
    MTL::ComputePipelineState** last_pso = nullptr);

class ZipSRInplaceStepPrimitive : public mlx::core::Primitive {
 public:
  ZipSRInplaceStepPrimitive(mlx::core::Stream stream, ZipSRStaticConfig cfg)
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
  const char* name() const override { return "ZipSRInplaceStepPrimitive"; }
  const ZipSRStaticConfig& config() const noexcept { return cfg_; }

 private:
  ZipSRStaticConfig cfg_;
};

class ZipSRBatchInplaceStepPrimitive : public mlx::core::Primitive {
 public:
  ZipSRBatchInplaceStepPrimitive(mlx::core::Stream stream, std::vector<ZipSRStaticConfig> cfgs)
      : mlx::core::Primitive(stream), cfgs_(std::move(cfgs)) {}

  void eval_cpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override;
  void eval_gpu(
      const std::vector<mlx::core::array>& inputs,
      std::vector<mlx::core::array>& outputs) override;
  bool is_equivalent(const mlx::core::Primitive& other) const override;
  std::vector<mlx::core::Shape> output_shapes(
      const std::vector<mlx::core::array>& inputs) override;
  const char* name() const override { return "ZipSRBatchInplaceStepPrimitive"; }

 private:
  std::vector<ZipSRStaticConfig> cfgs_;
};

std::vector<mlx::core::array> zipsr_inplace_step(
    const mlx::core::array& p_bf16,
    const mlx::core::array& g_in,
    const mlx::core::array& m_q_packed,
    const mlx::core::array& m_scale,
    const mlx::core::array& v_q_packed,
    const mlx::core::array& v_scale,
    const mlx::core::array& dims_seed_flags,
    const mlx::core::array& fparams,
    const mlx::core::array& step_u,
    const ZipSRStaticConfig& cfg = {},
    mlx::core::StreamOrDevice s = {});

std::vector<std::vector<mlx::core::array>> zipsr_inplace_step_batch(
    const std::vector<std::vector<mlx::core::array>>& leaf_inputs,
    const std::vector<ZipSRStaticConfig>& leaf_cfgs,
    mlx::core::StreamOrDevice s = {});

}  // namespace zipsr_mlx
