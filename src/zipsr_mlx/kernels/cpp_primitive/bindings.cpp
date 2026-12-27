// Copyright 2026 A2O Labs (Apache-2.0).
// nanobind Python bindings for ZipSR-AdamW (K3/K3v/Batch), ZipSR-Muon (K2/K4), and emb_rowv (K5).

#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "zipsr_mlx_primitive.hpp"

namespace nb = nanobind;

NB_MODULE(zipsr_mlx_ext, m) {
  m.doc() = "Zero-CoW ZipSR-MLX C++26 Primitive extension (AdamW K3/K3v, Muon K2/K4, emb_rowv K5).";

  m.def(
      "zipsr_inplace_step",
      [](const mlx::core::array& p_bf16,
         const mlx::core::array& g_in,
         const mlx::core::array& m_q_packed,
         const mlx::core::array& m_scale,
         const mlx::core::array& v_q_packed,
         const mlx::core::array& v_scale,
         const mlx::core::array& dims_seed_flags,
         const mlx::core::array& fparams,
         const mlx::core::array& step_u,
         bool bf16_grad,
         uint32_t use_cautious,
         uint32_t m_nf4_sr,
         uint32_t n_rounds) {
        zipsr_mlx::ZipSRStaticConfig cfg{bf16_grad, use_cautious, m_nf4_sr, n_rounds};
        return zipsr_mlx::zipsr_inplace_step(
            p_bf16, g_in, m_q_packed, m_scale, v_q_packed, v_scale, dims_seed_flags, fparams,
            step_u, cfg);
      },
      nb::arg("p_bf16"), nb::arg("g_in"), nb::arg("m_q_packed"), nb::arg("m_scale"),
      nb::arg("v_q_packed"), nb::arg("v_scale"), nb::arg("dims_seed_flags"),
      nb::arg("fparams"), nb::arg("step_u"), nb::arg("bf16_grad") = false,
      nb::arg("use_cautious") = 1u, nb::arg("m_nf4_sr") = 0u, nb::arg("n_rounds") = 7u);

  m.def(
      "zipsr_inplace_step_batch",
      [](const std::vector<std::vector<mlx::core::array>>& leaf_inputs,
         const std::vector<bool>& bf16_grads,
         const std::vector<uint32_t>& use_cautious,
         const std::vector<uint32_t>& m_nf4_sr,
         const std::vector<uint32_t>& n_rounds) {
        const std::size_t n = leaf_inputs.size();
        if (bf16_grads.size() != n || use_cautious.size() != n || m_nf4_sr.size() != n ||
            n_rounds.size() != n) {
          throw std::invalid_argument(
              "zipsr_inplace_step_batch config vectors must match len(leaf_inputs).");
        }
        std::vector<zipsr_mlx::ZipSRStaticConfig> cfgs(n);
        for (std::size_t i = 0u; i < n; ++i) {
          cfgs[i] = {bf16_grads[i], use_cautious[i], m_nf4_sr[i], n_rounds[i]};
        }
        return zipsr_mlx::zipsr_inplace_step_batch(leaf_inputs, cfgs);
      },
      nb::arg("leaf_inputs"), nb::arg("bf16_grads"), nb::arg("use_cautious"),
      nb::arg("m_nf4_sr"), nb::arg("n_rounds"));

  m.def(
      "zipsr_muon_int8_step",
      [](const mlx::core::array& g_in,
         const mlx::core::array& mq_in,
         const mlx::core::array& ms_in,
         const mlx::core::array& dims,
         const mlx::core::array& fparams,
         const mlx::core::array& uparams,
         bool bf16_grad) {
        return zipsr_mlx::zipsr_muon_int8_step(
            g_in, mq_in, ms_in, dims, fparams, uparams, zipsr_mlx::ZipSRMuonInt8Config{bf16_grad});
      },
      nb::arg("g_in"), nb::arg("mq_in"), nb::arg("ms_in"), nb::arg("dims"),
      nb::arg("fparams"), nb::arg("uparams"), nb::arg("bf16_grad") = false);

  m.def(
      "zipsr_muon_writeback",
      [](const mlx::core::array& p_in,
         const mlx::core::array& o_in,
         const mlx::core::array& dims,
         const mlx::core::array& fparams,
         const mlx::core::array& uparams,
         bool bf16_ortho) {
        return zipsr_mlx::zipsr_muon_writeback(
            p_in, o_in, dims, fparams, uparams, zipsr_mlx::ZipSRMuonWbConfig{bf16_ortho});
      },
      nb::arg("p_in"), nb::arg("o_in"), nb::arg("dims"), nb::arg("fparams"),
      nb::arg("uparams"), nb::arg("bf16_ortho") = false);

  m.def(
      "zipsr_emb_rowv_dense_step",
      [](const mlx::core::array& p_bf16,
         const mlx::core::array& g_in,
         const mlx::core::array& v_row,
         const mlx::core::array& m_q_i8,
         const mlx::core::array& m_scale_i8,
         const mlx::core::array& dims_seed_flags,
         const mlx::core::array& fparams,
         const mlx::core::array& step_u,
         bool bf16_grad) {
        return zipsr_mlx::zipsr_emb_rowv_dense_step(
            p_bf16, g_in, v_row, m_q_i8, m_scale_i8, dims_seed_flags, fparams, step_u,
            zipsr_mlx::ZipSREmbRowvConfig{bf16_grad});
      },
      nb::arg("p_bf16"), nb::arg("g_in"), nb::arg("v_row"), nb::arg("m_q_i8"),
      nb::arg("m_scale_i8"), nb::arg("dims_seed_flags"), nb::arg("fparams"),
      nb::arg("step_u"), nb::arg("bf16_grad") = false);

  m.def(
      "validate_nocopy_16kib_alignment",
      [](std::uintptr_t base_addr, std::size_t file_size) {
        zipsr_mlx::validate_nocopy_16kib_alignment(
            reinterpret_cast<const void*>(base_addr), file_size);
        return true;
      },
      nb::arg("base_addr"), nb::arg("file_size"));

  m.def("donation_map", []() {
    std::vector<std::pair<std::size_t, std::size_t>> pairs;
    for (const auto& e : zipsr_mlx::kAdamWDonationMap) pairs.emplace_back(e.input_slot, e.output_slot);
    return pairs;
  });
  m.def("muon_donation_map", []() {
    std::vector<std::pair<std::size_t, std::size_t>> pairs;
    for (const auto& e : zipsr_mlx::kMuonDonationMap) pairs.emplace_back(e.input_slot, e.output_slot);
    return pairs;
  });
  m.def("muon_wb_donation_map", []() {
    std::vector<std::pair<std::size_t, std::size_t>> pairs;
    for (const auto& e : zipsr_mlx::kMuonWbDonationMap) pairs.emplace_back(e.input_slot, e.output_slot);
    return pairs;
  });
  m.def("emb_rowv_donation_map", []() {
    std::vector<std::pair<std::size_t, std::size_t>> pairs;
    for (const auto& e : zipsr_mlx::kEmbRowvDonationMap) pairs.emplace_back(e.input_slot, e.output_slot);
    return pairs;
  });

  m.def("resolve_ext_dir", &zipsr_mlx::resolve_ext_dir);
  m.def("compiled_mlx_version", &zipsr_mlx::compiled_mlx_version);
  m.def("backend_info", []() {
    nb::dict info;
    info["compiled_mlx_version"] = zipsr_mlx::compiled_mlx_version();
    info["metal_compile_path"] = zipsr_mlx::metal_compile_path();
    info["batch_chunk_size"] = zipsr_mlx::kAdamWBatchChunkSize;
    info["ext_dir"] = zipsr_mlx::resolve_ext_dir();
    return info;
  });
}
