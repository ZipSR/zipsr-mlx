// Copyright 2026 A2O Labs (Apache-2.0).
// K=16 chunked lazy multi-leaf ZipSRBatchInplaceStepPrimitive with O(N) disjointness index,
// same-PSO dedup, and ConcurrentContext restricted to small leaves (numel < 65536).

#include "zipsr_adamw_primitive.hpp"
#include "zipsr_metal_library.hpp"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "mlx/backend/metal/device.h"

static_assert(__cplusplus > 202002L, "C++26 / c++2c dialect flag required");

namespace zipsr_mlx {

void ZipSRBatchInplaceStepPrimitive::eval_cpu(
    const std::vector<mlx::core::array>& inputs,
    std::vector<mlx::core::array>& outputs) {
  (void)inputs;
  (void)outputs;
  throw std::runtime_error(
      "ZipSRBatchInplaceStepPrimitive::eval_cpu is unimplemented; use core.oracle on CPU.");
}

void ZipSRBatchInplaceStepPrimitive::eval_gpu(
    const std::vector<mlx::core::array>& inputs,
    std::vector<mlx::core::array>& outputs) {
  const std::size_t n_leaves = cfgs_.size();
  if (inputs.size() != n_leaves * kAdamWInputCount ||
      outputs.size() != n_leaves * kAdamWOutputCount) {
    throw std::invalid_argument(
        "ZipSRBatchInplaceStepPrimitive expects 9*N inputs and 5*N outputs.");
  }
  if (n_leaves == 0u) {
    return;
  }
  std::size_t max_leaf_numel = 0u;
  for (std::size_t i = 0u; i < n_leaves; ++i) {
    validate_adamw_eval_inputs(
        inputs, i * kAdamWInputCount, outputs, i * kAdamWOutputCount, cfgs_[i]);
    max_leaf_numel = std::max(max_leaf_numel, inputs[i * kAdamWInputCount].size());
  }
  release_non_owner_sibling_inputs(inputs, outputs);
  BufferDisjointnessIndex disjoint_index(inputs);
  auto s = stream();
  auto& d = mlx::core::metal::device(s.device);

  // Phase 1: strictly donate/allocate ALL leaves & slots before any encoder binding.
  std::vector<PreparedAdamWLeaf> prepared;
  prepared.reserve(n_leaves);
  for (std::size_t i = 0u; i < n_leaves; ++i) {
    prepared.push_back(prepare_adamw_leaf_buffers(
        inputs, i * kAdamWInputCount, outputs, i * kAdamWOutputCount, s, d, &disjoint_index));
  }

  bool all_chunk_disjoint = true;
  for (std::size_t i = 0u; i < n_leaves && all_chunk_disjoint; ++i) {
    for (const auto& pair : kAdamWDonationMap) {
      if (!disjoint_index.is_disjoint(inputs, i * kAdamWInputCount + pair.input_slot)) {
        all_chunk_disjoint = false;
        break;
      }
    }
  }

  // Phase 2: bind & dispatch only (zero donation/allocation inside Phase 2).
  auto* lib = load_zipsr_metal_library(d, resolve_ext_dir());
  auto& enc = mlx::core::metal::get_command_encoder(s);
  MTL::ComputePipelineState* last_pso = nullptr;
  if (all_chunk_disjoint || max_leaf_numel < kAdamWConcurrentMaxNumel) {
    mlx::core::metal::CommandEncoder::ConcurrentContext concurrent(enc);
    for (std::size_t i = 0u; i < n_leaves; ++i) {
      bind_and_dispatch_adamw_leaf(
          prepared[i], outputs, i * kAdamWOutputCount, cfgs_[i], d, enc, lib, &last_pso);
    }
    return;
  }
  for (std::size_t i = 0u; i < n_leaves; ++i) {
    bind_and_dispatch_adamw_leaf(
        prepared[i], outputs, i * kAdamWOutputCount, cfgs_[i], d, enc, lib, &last_pso);
  }
}

bool ZipSRBatchInplaceStepPrimitive::is_equivalent(const mlx::core::Primitive& other) const {
  const auto* o = dynamic_cast<const ZipSRBatchInplaceStepPrimitive*>(&other);
  if (o == nullptr || cfgs_.size() != o->cfgs_.size()) {
    return false;
  }
  for (std::size_t i = 0u; i < cfgs_.size(); ++i) {
    if (cfgs_[i].bf16_grad != o->cfgs_[i].bf16_grad ||
        cfgs_[i].use_cautious != o->cfgs_[i].use_cautious ||
        cfgs_[i].m_nf4_sr != o->cfgs_[i].m_nf4_sr ||
        cfgs_[i].n_rounds != o->cfgs_[i].n_rounds) {
      return false;
    }
  }
  return true;
}

std::vector<mlx::core::Shape> ZipSRBatchInplaceStepPrimitive::output_shapes(
    const std::vector<mlx::core::array>& inputs) {
  const std::size_t n_leaves = cfgs_.size();
  if (inputs.size() != n_leaves * kAdamWInputCount) {
    throw std::invalid_argument(
        "ZipSRBatchInplaceStepPrimitive::output_shapes expects 9*N inputs.");
  }
  std::vector<mlx::core::Shape> shapes;
  shapes.reserve(n_leaves * kAdamWOutputCount);
  for (std::size_t i = 0u; i < n_leaves; ++i) {
    const std::size_t ib = i * kAdamWInputCount;
    shapes.push_back(inputs[ib + 0u].shape());
    shapes.push_back(inputs[ib + 2u].shape());
    shapes.push_back(inputs[ib + 3u].shape());
    shapes.push_back(inputs[ib + 4u].shape());
    shapes.push_back(inputs[ib + 5u].shape());
  }
  return shapes;
}

std::vector<std::vector<mlx::core::array>> zipsr_inplace_step_batch(
    const std::vector<std::vector<mlx::core::array>>& leaf_inputs,
    const std::vector<ZipSRStaticConfig>& leaf_cfgs,
    mlx::core::StreamOrDevice s) {
  if (leaf_inputs.size() != leaf_cfgs.size()) {
    throw std::invalid_argument("leaf_inputs and leaf_cfgs must have equal length.");
  }
  const std::size_t n_total = leaf_inputs.size();
  if (n_total == 0u) {
    return {};
  }
  auto stream = mlx::core::to_stream(s);
  std::vector<std::vector<mlx::core::array>> results(n_total);
  for (std::size_t start = 0u; start < n_total; start += kAdamWBatchChunkSize) {
    const std::size_t end = std::min(start + kAdamWBatchChunkSize, n_total);
    const std::size_t chunk_n = end - start;
    std::vector<mlx::core::array> flat_inputs;
    std::vector<mlx::core::Dtype> out_dtypes;
    std::vector<ZipSRStaticConfig> chunk_cfgs;
    flat_inputs.reserve(chunk_n * kAdamWInputCount);
    out_dtypes.reserve(chunk_n * kAdamWOutputCount);
    chunk_cfgs.reserve(chunk_n);
    for (std::size_t i = start; i < end; ++i) {
      const auto& in = leaf_inputs[i];
      if (in.size() != kAdamWInputCount) {
        throw std::invalid_argument("Each batch leaf entry must contain exactly 9 inputs.");
      }
      for (std::size_t k = 0u; k < kAdamWInputCount; ++k) {
        flat_inputs.push_back(ensure_row_contiguous(in[k], stream));
      }
      out_dtypes.push_back(in[0].dtype());
      out_dtypes.push_back(in[2].dtype());
      out_dtypes.push_back(in[3].dtype());
      out_dtypes.push_back(in[4].dtype());
      out_dtypes.push_back(in[5].dtype());
      chunk_cfgs.push_back(leaf_cfgs[i]);
    }
    auto prim = std::make_shared<ZipSRBatchInplaceStepPrimitive>(stream, std::move(chunk_cfgs));
    std::vector<mlx::core::Shape> out_shapes = prim->output_shapes(flat_inputs);
    std::vector<mlx::core::array> flat_outs =
        mlx::core::array::make_arrays(out_shapes, out_dtypes, prim, flat_inputs);
    for (std::size_t j = 0u; j < chunk_n; ++j) {
      const std::size_t ob = j * kAdamWOutputCount;
      results[start + j].assign(
          flat_outs.begin() + static_cast<std::ptrdiff_t>(ob),
          flat_outs.begin() + static_cast<std::ptrdiff_t>(ob + kAdamWOutputCount));
    }
  }
  return results;
}

}  // namespace zipsr_mlx
