// Copyright 2026 A2O Labs (Apache-2.0).
// C++26 MLX Primitive implementation for Mode B lazy_row_v_int8_m.
// Strict two-phase eval_gpu; enc.add_temporary is strictly used ONLY for internal scratch buffers.

#include "zipsr_emb_lazy_primitive.hpp"
#include "zipsr_metal_library.hpp"

#include <cstddef>
#include <stdexcept>
#include <vector>

#include "mlx/allocator.h"
#include "mlx/backend/metal/device.h"

static_assert(__cplusplus > 202002L, "C++26 / c++2c dialect flag required");

namespace zipsr_mlx {

namespace {

template <std::size_t N>
bool donate_lazy_all_or_allocate(
    const std::vector<mlx::core::array>& inputs,
    std::vector<mlx::core::array>& outputs,
    const std::array<DonationPair, N>& dmap,
    const BufferDisjointnessIndex& disjoint_index) {
  bool all_donated = true;
  for (const auto& pair : dmap) {
    const auto& in_arr = require_row_contiguous(inputs[pair.input_slot], "emb_lazy_state");
    if (!can_donate_array(in_arr) || !disjoint_index.is_disjoint(inputs, pair.input_slot)) {
      all_donated = false;
      break;
    }
  }
  for (const auto& pair : dmap) {
    if (all_donated) {
      outputs[pair.output_slot].copy_shared_buffer(inputs[pair.input_slot]);
    } else {
      outputs[pair.output_slot].set_data(
          mlx::core::allocator::malloc(outputs[pair.output_slot].nbytes()));
    }
  }
  return all_donated;
}

void validate_emb_lazy_flush(
    const std::vector<mlx::core::array>& inputs,
    const std::vector<mlx::core::array>& outputs) {
  if (inputs.size() != kEmbLazyFlushInputCount || outputs.size() != kEmbLazyOutputCount) {
    throw std::invalid_argument("ZipSREmbRowvLazyPrimitive flush expects 11 inputs and 5 outputs.");
  }
  if (inputs[0].dtype() != mlx::core::bfloat16 || inputs[0].ndim() != 2) {
    throw std::invalid_argument("emb_lazy flush p_in must be 2D bfloat16.");
  }
  validate_numel_bounds(inputs[0].size(), "ZipSREmbRowvLazyPrimitive flush p_in");
  if (inputs[4].dtype() != mlx::core::uint32 || inputs[4].shape(0) != inputs[0].shape(0)) {
    throw std::invalid_argument("emb_lazy flush last_step must be uint32[V].");
  }
  for (std::size_t k = 0u; k < kEmbLazyFlushInputCount; ++k) {
    (void)require_row_contiguous(inputs[k], "emb_lazy_flush_input");
  }
}

void validate_emb_lazy_step(
    const std::vector<mlx::core::array>& inputs,
    const std::vector<mlx::core::array>& outputs,
    const ZipSREmbLazyConfig& cfg) {
  if (inputs.size() != kEmbLazyInputCount || outputs.size() != kEmbLazyOutputCount) {
    throw std::invalid_argument("ZipSREmbRowvLazyPrimitive step expects 13 inputs and 5 outputs.");
  }
  if (inputs[0].dtype() != mlx::core::bfloat16 || inputs[0].ndim() != 2) {
    throw std::invalid_argument("emb_lazy p_in must be 2D bfloat16.");
  }
  validate_numel_bounds(inputs[0].size(), "ZipSREmbRowvLazyPrimitive p_in");
  const auto exp_g = cfg.bf16_grad ? mlx::core::bfloat16 : mlx::core::float32;
  if (inputs[1].dtype() != exp_g || inputs[1].ndim() != 2 || inputs[1].shape(1) != inputs[0].shape(1)) {
    throw std::invalid_argument("emb_lazy g_uniq dtype/shape mismatch.");
  }
  if (inputs[2].dtype() != mlx::core::uint32 || inputs[2].ndim() != 1 ||
      inputs[2].shape(0) != inputs[1].shape(0)) {
    throw std::invalid_argument("emb_lazy uniq_ids must be uint32[U] matching g_uniq rows.");
  }
  if (inputs[6].dtype() != mlx::core::uint32 || inputs[6].shape(0) != inputs[0].shape(0)) {
    throw std::invalid_argument("emb_lazy last_step must be uint32[V].");
  }
  for (std::size_t k = 0u; k < kEmbLazyInputCount; ++k) {
    (void)require_row_contiguous(inputs[k], "emb_lazy_input");
  }
}

}  // namespace

void ZipSREmbRowvLazyPrimitive::eval_cpu(
    const std::vector<mlx::core::array>& inputs,
    std::vector<mlx::core::array>& outputs) {
  (void)inputs;
  (void)outputs;
  throw std::runtime_error(
      "ZipSREmbRowvLazyPrimitive::eval_cpu is unimplemented; use _emb_lazy_ops on CPU.");
}

void ZipSREmbRowvLazyPrimitive::eval_gpu(
    const std::vector<mlx::core::array>& inputs,
    std::vector<mlx::core::array>& outputs) {
  // Phase 1: validate, donate/allocate all 5 state outputs strictly before any encoder bind.
  bool all_donated = false;
  if (cfg_.flush_only) {
    validate_emb_lazy_flush(inputs, outputs);
    release_non_owner_sibling_inputs(inputs, outputs);
    BufferDisjointnessIndex di(inputs);
    all_donated = donate_lazy_all_or_allocate(inputs, outputs, kEmbLazyFlushDonationMap, di);
  } else {
    validate_emb_lazy_step(inputs, outputs, cfg_);
    release_non_owner_sibling_inputs(inputs, outputs);
    BufferDisjointnessIndex di(inputs);
    all_donated = donate_lazy_all_or_allocate(inputs, outputs, kEmbLazyDonationMap, di);
  }

  auto s = stream();
  auto& d = mlx::core::metal::device(s.device);
  const std::size_t cols = static_cast<std::size_t>(inputs[0].shape(1));
  const std::size_t n_blk = (cols + 127u) / 128u;
  const std::size_t u_count = cfg_.flush_only ? 0u : static_cast<std::size_t>(inputs[2].shape(0));
  const bool use_2d =
      (!cfg_.flush_only) &&
      (cfg_.force_grid_mode == 2 || (cfg_.force_grid_mode == 0 && u_count < 512u && cols >= 2048u));

  // Internal non-output scratch buffers ONLY (never register outputs[k] in add_temporary!).
  mlx::core::array blk_g2({static_cast<int>(u_count * n_blk)}, mlx::core::float32, nullptr, {});
  mlx::core::array row_scalars({static_cast<int>(u_count * 6u)}, mlx::core::float32, nullptr, {});
  mlx::core::array row_sprev({static_cast<int>(u_count)}, mlx::core::uint32, nullptr, {});
  if (use_2d) {
    blk_g2.set_data(mlx::core::allocator::malloc(blk_g2.nbytes()));
    row_scalars.set_data(mlx::core::allocator::malloc(row_scalars.nbytes()));
    row_sprev.set_data(mlx::core::allocator::malloc(row_sprev.nbytes()));
  }

  // Phase 2: bind & dispatch only.
  auto* lib = load_zipsr_metal_library(d, resolve_ext_dir());
  auto& enc = mlx::core::metal::get_command_encoder(s);
  if (!all_donated) {
    auto* k_copy = get_cached_kernel(d, lib, "zipsr_copy_u8");
    const auto& dmap = cfg_.flush_only ? kEmbLazyFlushDonationMap : kEmbLazyDonationMap;
    for (const auto& pair : dmap) {
      const std::size_t nb = outputs[pair.output_slot].nbytes();
      if (nb == 0u) {
        continue;
      }
      enc.set_compute_pipeline_state(k_copy);
      enc.set_input_array(inputs[pair.input_slot], 0);
      enc.set_output_array(outputs[pair.output_slot], 1);
      const std::size_t tg = nb < 256u ? nb : 256u;
      enc.dispatch_threads(MTL::Size(nb, 1, 1), MTL::Size(tg, 1, 1));
    }
  }
  if (cfg_.flush_only) {
    auto* k = get_cached_kernel(d, lib, "zipsr_emb_rowv_lazy_flush");
    enc.set_compute_pipeline_state(k);
    for (std::size_t i = 0u; i < kEmbLazyFlushInputCount; ++i) {
      enc.set_input_array(inputs[i], static_cast<int>(i));
    }
    for (std::size_t o = 0u; o < kEmbLazyOutputCount; ++o) {
      enc.set_output_array(outputs[o], static_cast<int>(kEmbLazyFlushInputCount + o));
    }
    const std::size_t rows = static_cast<std::size_t>(inputs[0].shape(0));
    enc.dispatch_threadgroups(MTL::Size(rows, 1, 1), MTL::Size(32u, 1, 1));
    return;
  }

  if (use_2d) {
    enc.add_temporary(blk_g2);
    enc.add_temporary(row_scalars);
    enc.add_temporary(row_sprev);
    // Pass 1a: per-block g^2 only.
    const char* k1_name =
        cfg_.bf16_grad ? "zipsr_emb_rowv_lazy_2d_p1_bf16g" : "zipsr_emb_rowv_lazy_2d_p1_f32g";
    auto* k1 = get_cached_kernel(d, lib, k1_name);
    enc.set_compute_pipeline_state(k1);
    enc.set_input_array(inputs[1], 0);
    enc.set_input_array(inputs[2], 1);
    enc.set_input_array(inputs[11], 2);
    enc.set_output_array(blk_g2, 3);
    enc.dispatch_threadgroups(MTL::Size(u_count, n_blk, 1), MTL::Size(32u, 1, 1));

    // Pass 1b: 1 TG per active row updates v_row_out/last_step_out once and writes scalars.
    auto* k1b = get_cached_kernel(d, lib, "zipsr_emb_rowv_lazy_2d_row_scalars");
    enc.set_compute_pipeline_state(k1b);
    enc.set_input_array(inputs[2], 0);
    enc.set_input_array(inputs[3], 1);
    enc.set_input_array(inputs[6], 2);
    enc.set_input_array(inputs[7], 3);
    enc.set_input_array(inputs[8], 4);
    enc.set_input_array(inputs[9], 5);
    enc.set_input_array(inputs[10], 6);
    enc.set_input_array(inputs[11], 7);
    enc.set_input_array(inputs[12], 8);
    enc.set_input_array(blk_g2, 9);
    enc.set_output_array(outputs[1], 10);
    enc.set_output_array(outputs[4], 11);
    enc.set_output_array(row_scalars, 12);
    enc.set_output_array(row_sprev, 13);
    enc.dispatch_threadgroups(MTL::Size(u_count, 1, 1), MTL::Size(32u, 1, 1));

    // Pass 2: read-only row_scalars/row_sprev; never binds or mutates v_row or last_step.
    const char* k2_name =
        cfg_.bf16_grad ? "zipsr_emb_rowv_lazy_2d_p2_bf16g" : "zipsr_emb_rowv_lazy_2d_p2_f32g";
    auto* k2 = get_cached_kernel(d, lib, k2_name);
    enc.set_compute_pipeline_state(k2);
    enc.set_input_array(inputs[0], 0);
    enc.set_input_array(inputs[1], 1);
    enc.set_input_array(inputs[2], 2);
    enc.set_input_array(inputs[4], 3);
    enc.set_input_array(inputs[5], 4);
    enc.set_input_array(inputs[11], 5);
    enc.set_input_array(inputs[12], 6);
    enc.set_input_array(row_scalars, 7);
    enc.set_input_array(row_sprev, 8);
    enc.set_output_array(outputs[0], 9);
    enc.set_output_array(outputs[2], 10);
    enc.set_output_array(outputs[3], 11);
    enc.dispatch_threadgroups(MTL::Size(u_count, n_blk, 1), MTL::Size(32u, 1, 1));
    return;
  }

  const char* kname =
      cfg_.bf16_grad ? "zipsr_emb_rowv_lazy_1d_bf16g" : "zipsr_emb_rowv_lazy_1d_f32g";
  auto* k = get_cached_kernel(d, lib, kname);
  enc.set_compute_pipeline_state(k);
  for (std::size_t i = 0u; i < kEmbLazyInputCount; ++i) {
    enc.set_input_array(inputs[i], static_cast<int>(i));
  }
  for (std::size_t o = 0u; o < kEmbLazyOutputCount; ++o) {
    enc.set_output_array(outputs[o], static_cast<int>(kEmbLazyInputCount + o));
  }
  enc.dispatch_threadgroups(MTL::Size(u_count, 1, 1), MTL::Size(32u, 1, 1));
}

bool ZipSREmbRowvLazyPrimitive::is_equivalent(const mlx::core::Primitive& other) const {
  const auto* o = dynamic_cast<const ZipSREmbRowvLazyPrimitive*>(&other);
  return o != nullptr && cfg_.bf16_grad == o->cfg_.bf16_grad &&
         cfg_.flush_only == o->cfg_.flush_only && cfg_.force_grid_mode == o->cfg_.force_grid_mode;
}

std::vector<mlx::core::Shape> ZipSREmbRowvLazyPrimitive::output_shapes(
    const std::vector<mlx::core::array>& inputs) {
  if (cfg_.flush_only) {
    return {inputs[0].shape(), inputs[1].shape(), inputs[2].shape(), inputs[3].shape(), inputs[4].shape()};
  }
  return {inputs[0].shape(), inputs[3].shape(), inputs[4].shape(), inputs[5].shape(), inputs[6].shape()};
}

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
    const ZipSREmbLazyConfig& cfg,
    mlx::core::StreamOrDevice s) {
  auto stream = mlx::core::to_stream(s);
  auto prim = std::make_shared<ZipSREmbRowvLazyPrimitive>(stream, cfg);
  std::vector<mlx::core::array> inputs = {
      ensure_row_contiguous(p_bf16, stream), ensure_row_contiguous(g_uniq, stream),
      ensure_row_contiguous(uniq_ids, stream), ensure_row_contiguous(v_row, stream),
      ensure_row_contiguous(m_q_i8, stream), ensure_row_contiguous(m_scale_i8, stream),
      ensure_row_contiguous(last_step, stream), ensure_row_contiguous(d_wd_tbl, stream),
      ensure_row_contiguous(alpha_tbl, stream), ensure_row_contiguous(b1_tbl, stream),
      ensure_row_contiguous(b2_tbl, stream), ensure_row_contiguous(dims_u, stream),
      ensure_row_contiguous(fparams, stream),
  };
  std::vector<mlx::core::Dtype> out_dtypes = {
      p_bf16.dtype(), v_row.dtype(), m_q_i8.dtype(), m_scale_i8.dtype(), last_step.dtype()};
  return mlx::core::array::make_arrays(prim->output_shapes(inputs), out_dtypes, prim, inputs);
}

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
    mlx::core::StreamOrDevice s) {
  auto stream = mlx::core::to_stream(s);
  ZipSREmbLazyConfig cfg;
  cfg.flush_only = true;
  auto prim = std::make_shared<ZipSREmbRowvLazyPrimitive>(stream, cfg);
  std::vector<mlx::core::array> inputs = {
      ensure_row_contiguous(p_bf16, stream), ensure_row_contiguous(v_row, stream),
      ensure_row_contiguous(m_q_i8, stream), ensure_row_contiguous(m_scale_i8, stream),
      ensure_row_contiguous(last_step, stream), ensure_row_contiguous(d_wd_tbl, stream),
      ensure_row_contiguous(alpha_tbl, stream), ensure_row_contiguous(b1_tbl, stream),
      ensure_row_contiguous(b2_tbl, stream), ensure_row_contiguous(dims_u, stream),
      ensure_row_contiguous(fparams, stream),
  };
  std::vector<mlx::core::Dtype> out_dtypes = {
      p_bf16.dtype(), v_row.dtype(), m_q_i8.dtype(), m_scale_i8.dtype(), last_step.dtype()};
  return mlx::core::array::make_arrays(prim->output_shapes(inputs), out_dtypes, prim, inputs);
}

}  // namespace zipsr_mlx
