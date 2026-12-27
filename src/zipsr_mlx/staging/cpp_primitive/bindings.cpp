// Copyright 2026 A2O Labs (Apache-2.0).
// nanobind Python bindings for ZipSRInplaceStepPrimitive (9-input packed ABI, D-1..D-8).

#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <utility>
#include <vector>

#include "zipsr_mlx_primitive.hpp"

namespace nb = nanobind;

NB_MODULE(zipsr_mlx_ext, m) {
  m.doc() = "Zero-CoW ZipSR-MLX C++ Primitive extension (D-1..D-8, packed 14/31 Metal 3.1 ABI).";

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
        zipsr_mlx::ZipSRStaticConfig cfg;
        cfg.bf16_grad = bf16_grad;
        cfg.use_cautious = use_cautious;
        cfg.m_nf4_sr = m_nf4_sr;
        cfg.n_rounds = n_rounds;
        return zipsr_mlx::zipsr_inplace_step(
            p_bf16,
            g_in,
            m_q_packed,
            m_scale,
            v_q_packed,
            v_scale,
            dims_seed_flags,
            fparams,
            step_u,
            cfg);
      },
      nb::arg("p_bf16"),
      nb::arg("g_in"),
      nb::arg("m_q_packed"),
      nb::arg("m_scale"),
      nb::arg("v_q_packed"),
      nb::arg("v_scale"),
      nb::arg("dims_seed_flags"),
      nb::arg("fparams"),
      nb::arg("step_u"),
      nb::arg("bf16_grad") = false,
      nb::arg("use_cautious") = 1u,
      nb::arg("m_nf4_sr") = 0u,
      nb::arg("n_rounds") = 7u);

  m.def(
      "validate_nocopy_16kib_alignment",
      [](std::uintptr_t base_addr, std::size_t file_size) {
        zipsr_mlx::validate_nocopy_16kib_alignment(
            reinterpret_cast<const void*>(base_addr), file_size);
        return true;
      },
      nb::arg("base_addr"),
      nb::arg("file_size"));

  m.def("donation_map", []() {
    std::vector<std::pair<std::size_t, std::size_t>> pairs;
    pairs.reserve(zipsr_mlx::kAdamWDonationMap.size());
    for (const auto& entry : zipsr_mlx::kAdamWDonationMap) {
      pairs.emplace_back(entry.input_slot, entry.output_slot);
    }
    return pairs;
  });

  m.def("resolve_ext_dir", &zipsr_mlx::resolve_ext_dir);
}
