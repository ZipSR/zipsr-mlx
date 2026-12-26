// Copyright 2026 A2O Labs (Apache-2.0).
// nanobind Python bindings for ZipSRInplaceStepPrimitive.

#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

#include "zipsr_mlx_primitive.hpp"

namespace nb = nanobind;

NB_MODULE(zipsr_mlx_ext, m) {
  m.doc() = "Zero-CoW ZipSR-MLX C++ Primitive extension (solves mlx#2547).";

  m.def(
      "zipsr_inplace_step",
      [](const mlx::core::array& p_bf16,
         const mlx::core::array& g_f32,
         const mlx::core::array& m_q_packed,
         const mlx::core::array& m_scale,
         const mlx::core::array& v_q_packed,
         const mlx::core::array& v_scale,
         float lr,
         float beta1,
         float beta2,
         float eps,
         float weight_decay,
         float inv_bc1,
         float inv_sqrt_bc2,
         float one_m_beta1,
         float one_m_beta2,
         float lr_wd_host,
         uint32_t seed_lo,
         uint32_t seed_hi,
         uint32_t step_lo,
         uint32_t step_hi,
         uint32_t is_first,
         uint32_t use_cautious,
         uint32_t m_nf4_sr,
         uint32_t n_rounds) {
        zipsr_mlx::StepHyperParams hp;
        hp.lr = lr;
        hp.beta1 = beta1;
        hp.beta2 = beta2;
        hp.eps = eps;
        hp.weight_decay = weight_decay;
        hp.inv_bc1 = inv_bc1;
        hp.inv_sqrt_bc2 = inv_sqrt_bc2;
        hp.one_m_beta1 = one_m_beta1;
        hp.one_m_beta2 = one_m_beta2;
        hp.lr_wd_host = lr_wd_host;
        hp.seed_lo = seed_lo;
        hp.seed_hi = seed_hi;
        hp.step_lo = step_lo;
        hp.step_hi = step_hi;
        hp.is_first = is_first;
        hp.use_cautious = use_cautious;
        hp.m_nf4_sr = m_nf4_sr;
        hp.n_rounds = n_rounds;
        return zipsr_mlx::zipsr_inplace_step(
            p_bf16, g_f32, m_q_packed, m_scale, v_q_packed, v_scale, hp);
      },
      nb::arg("p_bf16"),
      nb::arg("g_f32"),
      nb::arg("m_q_packed"),
      nb::arg("m_scale"),
      nb::arg("v_q_packed"),
      nb::arg("v_scale"),
      nb::arg("lr"),
      nb::arg("beta1") = 0.9f,
      nb::arg("beta2") = 0.999f,
      nb::arg("eps") = 1e-8f,
      nb::arg("weight_decay") = 0.0f,
      nb::arg("inv_bc1") = 1.0f,
      nb::arg("inv_sqrt_bc2") = 1.0f,
      nb::arg("one_m_beta1") = 0.1f,
      nb::arg("one_m_beta2") = 0.001f,
      nb::arg("lr_wd_host") = 0.0f,
      nb::arg("seed_lo") = 0u,
      nb::arg("seed_hi") = 0u,
      nb::arg("step_lo") = 1u,
      nb::arg("step_hi") = 0u,
      nb::arg("is_first") = 1u,
      nb::arg("use_cautious") = 1u,
      nb::arg("m_nf4_sr") = 0u,
      nb::arg("n_rounds") = 7u);
}
