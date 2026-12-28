// Copyright 2026 A2O Labs (Apache-2.0).
// C++26 MLX Primitive implementation for ZipSR-AdamW (Kernel 3 / 3v) single-leaf dispatch
// with 3-tier adaptive TG (32/128/256), stack std::array slot staging, and cached PSOs.

#include "zipsr_adamw_primitive.hpp"
#include "zipsr_metal_library.hpp"

#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "mlx/backend/metal/device.h"

static_assert(__cplusplus > 202002L, "C++26 / c++2c dialect flag required");

namespace zipsr_mlx {

namespace {

inline bool is_vec4_16b_aligned(
    const std::array<mlx::core::array, 5>& reads,
    const std::vector<mlx::core::array>& outputs,
    std::size_t out_base) noexcept {
  const std::array<std::uintptr_t, 7> addrs = {{
      reinterpret_cast<std::uintptr_t>(reads[0].data<std::uint8_t>()),
      reinterpret_cast<std::uintptr_t>(reads[1].data<std::uint8_t>()),
      reinterpret_cast<std::uintptr_t>(reads[2].data<std::uint8_t>()),
      reinterpret_cast<std::uintptr_t>(reads[4].data<std::uint8_t>()),
      reinterpret_cast<std::uintptr_t>(outputs[out_base + 0u].data<std::uint8_t>()),
      reinterpret_cast<std::uintptr_t>(outputs[out_base + 1u].data<std::uint8_t>()),
      reinterpret_cast<std::uintptr_t>(outputs[out_base + 3u].data<std::uint8_t>()),
  }};
  return guards::all_ptrs_vec4_aligned(addrs);
}

}  // namespace

std::size_t select_vec4_tg_size(std::size_t n_blocks) noexcept {
  // Live Apple M4 A/B proved compile-time TG=32 (1 blk/SIMD) beats TG=128 and TG=256.
  (void)n_blocks;
  return kAdamWVec4ThreadgroupSize;
}

void validate_adamw_eval_inputs(
    const std::vector<mlx::core::array>& inputs,
    std::size_t in_base,
    const std::vector<mlx::core::array>& outputs,
    std::size_t out_base,
    const ZipSRStaticConfig& cfg) {
  if (in_base + kAdamWInputCount > inputs.size() ||
      out_base + kAdamWOutputCount > outputs.size()) {
    throw std::invalid_argument(
        "ZipSRInplaceStepPrimitive leaf offset out of bounds for 9 inputs and 5 outputs.");
  }
  const auto& p_in = inputs[in_base + 0u];
  const auto& g_in = inputs[in_base + 1u];
  const auto& mq_in = inputs[in_base + 2u];
  const auto& ms_in = inputs[in_base + 3u];
  const auto& vq_in = inputs[in_base + 4u];
  const auto& vs_in = inputs[in_base + 5u];
  const auto& dims_seed_flags = inputs[in_base + 6u];
  const auto& fparams = inputs[in_base + 7u];
  const auto& step_u = inputs[in_base + 8u];

  const std::size_t numel = p_in.size();
  validate_numel_bounds(numel, "ZipSRInplaceStepPrimitive p_in");
  if ((numel % 128u) != 0u) {
    throw std::invalid_argument(
        "ZipSRInplaceStepPrimitive requires numel > 0 and numel % 128 == 0.");
  }
  if (p_in.dtype() != mlx::core::bfloat16) {
    throw std::invalid_argument("p_in must have dtype bfloat16 (THM-ALIAS-4).");
  }
  const auto expected_g_dtype = cfg.bf16_grad ? mlx::core::bfloat16 : mlx::core::float32;
  if (g_in.dtype() != expected_g_dtype) {
    throw std::invalid_argument(
        "g_in dtype does not match ZipSRStaticConfig::bf16_grad (THM-ALIAS-4).");
  }
  if (g_in.shape() != p_in.shape() || g_in.size() != numel) {
    throw std::invalid_argument("g_in shape/size must equal p_in.shape() (THM-ALIAS-4).");
  }
  const std::size_t expected_packed = numel / 2u;
  const std::size_t expected_blocks = numel / 128u;
  if (mq_in.dtype() != mlx::core::uint8 || mq_in.size() != expected_packed ||
      vq_in.dtype() != mlx::core::uint8 || vq_in.size() != expected_packed) {
    throw std::invalid_argument("mq_in/vq_in must be uint8 with size numel / 2.");
  }
  if (ms_in.dtype() != mlx::core::float32 || ms_in.size() != expected_blocks ||
      vs_in.dtype() != mlx::core::float32 || vs_in.size() != expected_blocks) {
    throw std::invalid_argument("ms_in/vs_in must be float32 with size numel / 128.");
  }
  if (dims_seed_flags.dtype() != mlx::core::uint32 || dims_seed_flags.size() < 6u) {
    throw std::invalid_argument("dims_seed_flags must be uint32 with >= 6 elements.");
  }
  if (fparams.dtype() != mlx::core::float32 || fparams.size() < 11u) {
    throw std::invalid_argument("fparams must be float32 with >= 11 elements.");
  }
  if (step_u.dtype() != mlx::core::uint32 || step_u.size() < 3u) {
    throw std::invalid_argument("step_u must be uint32 with >= 3 elements.");
  }
  for (std::size_t k = 0u; k < kAdamWInputCount; ++k) {
    (void)require_row_contiguous(inputs[in_base + k], "adamw_input");
  }
}

PreparedAdamWLeaf prepare_adamw_leaf_buffers(
    const std::vector<mlx::core::array>& inputs,
    std::size_t in_base,
    std::vector<mlx::core::array>& outputs,
    std::size_t out_base,
    const mlx::core::Stream& s,
    mlx::core::metal::Device& d,
    const BufferDisjointnessIndex* disjoint_index) {
  std::array<mlx::core::array, kAdamWOutputCount> bound_state_reads = {{
      donate_or_allocate_output(inputs, in_base + kAdamWDonationMap[0].input_slot, outputs[out_base + 0u], s, d, disjoint_index),
      donate_or_allocate_output(inputs, in_base + kAdamWDonationMap[1].input_slot, outputs[out_base + 1u], s, d, disjoint_index),
      donate_or_allocate_output(inputs, in_base + kAdamWDonationMap[2].input_slot, outputs[out_base + 2u], s, d, disjoint_index),
      donate_or_allocate_output(inputs, in_base + kAdamWDonationMap[3].input_slot, outputs[out_base + 3u], s, d, disjoint_index),
      donate_or_allocate_output(inputs, in_base + kAdamWDonationMap[4].input_slot, outputs[out_base + 4u], s, d, disjoint_index),
  }};
  const auto& g_read = require_row_contiguous(inputs[in_base + 1u], "g_in");
  const auto& dims_read = require_row_contiguous(inputs[in_base + 6u], "dims_seed_flags");
  const auto& fparams_read = require_row_contiguous(inputs[in_base + 7u], "fparams");
  const auto& step_u_read = require_row_contiguous(inputs[in_base + 8u], "step_u");
  const std::array<mlx::core::array, 5> align_reads = {{
      bound_state_reads[0], g_read, bound_state_reads[1], bound_state_reads[2], bound_state_reads[3],
  }};
  return PreparedAdamWLeaf{
      std::move(bound_state_reads),
      &g_read,
      &dims_read,
      &fparams_read,
      &step_u_read,
      inputs[in_base + 0u].size() / 128u,
      is_vec4_16b_aligned(align_reads, outputs, out_base),
  };
}

void bind_and_dispatch_adamw_leaf(
    const PreparedAdamWLeaf& leaf,
    std::vector<mlx::core::array>& outputs,
    std::size_t out_base,
    const ZipSRStaticConfig& cfg,
    mlx::core::metal::Device& d,
    mlx::core::metal::CommandEncoder& enc,
    MTL::Library* lib,
    MTL::ComputePipelineState** last_pso) {
  const char* kernel_name = leaf.use_vec4
      ? (cfg.bf16_grad ? "zipsr_adamw_nf4_dyn4_step_vec4_bf16g"
                       : "zipsr_adamw_nf4_dyn4_step_vec4_f32g")
      : (cfg.bf16_grad ? "zipsr_adamw_nf4_dyn4_step_bf16g"
                       : "zipsr_adamw_nf4_dyn4_step_f32g");
  auto* kernel = get_cached_kernel(d, lib, kernel_name);
  if (last_pso == nullptr || *last_pso != kernel) {
    enc.set_compute_pipeline_state(kernel);
    if (last_pso != nullptr) {
      *last_pso = kernel;
    }
  }
  enc.set_input_array(leaf.state_reads[0], 0);
  enc.set_input_array(*leaf.g_read, 1);
  enc.set_input_array(leaf.state_reads[1], 2);
  enc.set_input_array(leaf.state_reads[2], 3);
  enc.set_input_array(leaf.state_reads[3], 4);
  enc.set_input_array(leaf.state_reads[4], 5);
  enc.set_output_array(outputs[out_base + 0u], 6);
  enc.set_output_array(outputs[out_base + 1u], 7);
  enc.set_output_array(outputs[out_base + 2u], 8);
  enc.set_output_array(outputs[out_base + 3u], 9);
  enc.set_output_array(outputs[out_base + 4u], 10);
  enc.set_input_array(*leaf.dims_read, 11);
  enc.set_input_array(*leaf.fparams_read, 12);
  enc.set_input_array(*leaf.step_u_read, 13);

  if (leaf.use_vec4) {
    const std::size_t tg_threads = select_vec4_tg_size(leaf.n_blocks);
    const std::size_t blocks_per_tg = tg_threads / 32u;
    const std::size_t n_tg = (leaf.n_blocks + blocks_per_tg - 1u) / blocks_per_tg;
    enc.dispatch_threadgroups(MTL::Size(n_tg, 1, 1), MTL::Size(tg_threads, 1, 1));
  } else {
    enc.dispatch_threadgroups(MTL::Size(leaf.n_blocks, 1, 1), MTL::Size(kAdamWThreadgroupSize, 1, 1));
  }
}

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
    const BufferDisjointnessIndex* disjoint_index,
    MTL::ComputePipelineState** last_pso) {
  PreparedAdamWLeaf leaf =
      prepare_adamw_leaf_buffers(inputs, in_base, outputs, out_base, s, d, disjoint_index);
  bind_and_dispatch_adamw_leaf(leaf, outputs, out_base, cfg, d, enc, lib, last_pso);
}

void ZipSRInplaceStepPrimitive::eval_cpu(
    const std::vector<mlx::core::array>& inputs,
    std::vector<mlx::core::array>& outputs) {
  (void)inputs;
  (void)outputs;
  throw std::runtime_error(
      "ZipSRInplaceStepPrimitive::eval_cpu is unimplemented; use zipsr_mlx.core.oracle on CPU.");
}

void ZipSRInplaceStepPrimitive::eval_gpu(
    const std::vector<mlx::core::array>& inputs,
    std::vector<mlx::core::array>& outputs) {
  if (inputs.size() != kAdamWInputCount || outputs.size() != kAdamWOutputCount) {
    throw std::invalid_argument(
        "ZipSRInplaceStepPrimitive expects exactly 9 inputs and 5 outputs.");
  }
  validate_adamw_eval_inputs(inputs, 0u, outputs, 0u, cfg_);
  release_non_owner_sibling_inputs(inputs, outputs);
  auto s = stream();
  auto& d = mlx::core::metal::device(s.device);
  PreparedAdamWLeaf leaf = prepare_adamw_leaf_buffers(inputs, 0u, outputs, 0u, s, d);
  auto* lib = load_zipsr_metal_library(d, resolve_ext_dir());
  auto& enc = mlx::core::metal::get_command_encoder(s);
  bind_and_dispatch_adamw_leaf(leaf, outputs, 0u, cfg_, d, enc, lib);
}

bool ZipSRInplaceStepPrimitive::is_equivalent(const mlx::core::Primitive& other) const {
  const auto* o = dynamic_cast<const ZipSRInplaceStepPrimitive*>(&other);
  return o != nullptr &&
         cfg_.bf16_grad == o->cfg_.bf16_grad &&
         cfg_.use_cautious == o->cfg_.use_cautious &&
         cfg_.m_nf4_sr == o->cfg_.m_nf4_sr &&
         cfg_.n_rounds == o->cfg_.n_rounds;
}

std::vector<mlx::core::Shape> ZipSRInplaceStepPrimitive::output_shapes(
    const std::vector<mlx::core::array>& inputs) {
  if (inputs.size() != kAdamWInputCount) {
    throw std::invalid_argument("ZipSRInplaceStepPrimitive::output_shapes expects 9 inputs.");
  }
  return {inputs[0].shape(), inputs[2].shape(), inputs[3].shape(), inputs[4].shape(), inputs[5].shape()};
}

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
    const ZipSRStaticConfig& cfg,
    mlx::core::StreamOrDevice s) {
  auto stream = mlx::core::to_stream(s);
  auto prim = std::make_shared<ZipSRInplaceStepPrimitive>(stream, cfg);
  std::vector<mlx::core::array> inputs = {
      ensure_row_contiguous(p_bf16, stream),
      ensure_row_contiguous(g_in, stream),
      ensure_row_contiguous(m_q_packed, stream),
      ensure_row_contiguous(m_scale, stream),
      ensure_row_contiguous(v_q_packed, stream),
      ensure_row_contiguous(v_scale, stream),
      ensure_row_contiguous(dims_seed_flags, stream),
      ensure_row_contiguous(fparams, stream),
      ensure_row_contiguous(step_u, stream),
  };
  std::vector<mlx::core::Shape> out_shapes = prim->output_shapes(inputs);
  std::vector<mlx::core::Dtype> out_dtypes = {
      p_bf16.dtype(), m_q_packed.dtype(), m_scale.dtype(), v_q_packed.dtype(), v_scale.dtype()};
  return mlx::core::array::make_arrays(out_shapes, out_dtypes, prim, inputs);
}

}  // namespace zipsr_mlx
