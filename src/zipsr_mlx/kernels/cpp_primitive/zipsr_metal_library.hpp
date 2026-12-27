// Copyright 2026 A2O Labs (Apache-2.0).
// Process-level cached Path A / Path B Metal library & ComputePipelineState resolver.

#pragma once

#include <string>

namespace MTL {
class ComputePipelineState;
class Library;
}

namespace mlx::core::metal {
class Device;
}

namespace zipsr_mlx {

std::string resolve_ext_dir();
std::string compiled_mlx_version();
std::string metal_compile_path();

MTL::Library* load_zipsr_metal_library(
    mlx::core::metal::Device& d,
    const std::string& ext_dir);

MTL::ComputePipelineState* get_cached_kernel(
    mlx::core::metal::Device& d,
    MTL::Library* lib,
    const char* kernel_name);

}  // namespace zipsr_mlx
