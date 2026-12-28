// Copyright 2026 A2O Labs (Apache-2.0).
// Process-level std::call_once cached Metal library loader (Path A .metallib /
// Path B runtime MTLMathModeSafe + MTLMathFloatingPointFunctionsPrecise).

#include "zipsr_metal_library.hpp"
#include "zipsr_formal_guards.hpp"

#include <dlfcn.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "mlx/backend/metal/device.h"

#ifdef __APPLE__
#include <objc/message.h>
#include <objc/runtime.h>
#endif

static_assert(__cplusplus > 202002L, "C++26 / c++2c dialect flag required");

#ifndef ZIPSR_ALLOW_RUNTIME_METAL_COMPILE
#define ZIPSR_ALLOW_RUNTIME_METAL_COMPILE 1
#endif

#ifndef ZIPSR_COMPILED_MLX_VERSION
#define ZIPSR_COMPILED_MLX_VERSION "unknown"
#endif

namespace zipsr_mlx {

namespace {

std::string g_compile_path = "uninitialized";

std::string read_metal_source_file(const std::string& ext_dir) {
  std::vector<std::filesystem::path> candidates;
  if (const char* env_src = std::getenv("ZIPSR_MLX_METAL_SRC")) {
    if (env_src[0] != '\0') {
      candidates.emplace_back(env_src);
    }
  }
  if (!ext_dir.empty()) {
    candidates.push_back(std::filesystem::path(ext_dir) / "zipsr_metal.metal");
    candidates.push_back(std::filesystem::path(ext_dir) / ".." / "zipsr_metal.metal");
  }
  for (const auto& path : candidates) {
    if (std::filesystem::is_regular_file(path)) {
      std::ifstream ifs(path);
      std::ostringstream oss;
      oss << ifs.rdbuf();
      const auto parent = path.parent_path();
      for (const char* companion :
           {"zipsr_metal_emb.metal", "zipsr_metal_ext.metal", "zipsr_metal_muon_wb.metal"}) {
        const auto comp_path = parent / companion;
        if (std::filesystem::is_regular_file(comp_path)) {
          std::ifstream comp_ifs(comp_path);
          oss << "\n" << comp_ifs.rdbuf();
        }
      }
      return oss.str();
    }
  }
  throw std::runtime_error("Path B runtime Metal compile could not locate zipsr_metal.metal");
}

#ifdef __APPLE__
struct CompileOptionsReleaser {
  MTL::CompileOptions* ptr;
  explicit CompileOptionsReleaser(MTL::CompileOptions* p) noexcept : ptr(p) {}
  CompileOptionsReleaser(const CompileOptionsReleaser&) = delete;
  CompileOptionsReleaser& operator=(const CompileOptionsReleaser&) = delete;
  ~CompileOptionsReleaser() {
    if (ptr != nullptr) {
      ptr->release();
    }
  }
};

MTL::Library* compile_path_b_library(mlx::core::metal::Device& d, const std::string& ext_dir) {
  static std::once_flag once;
  static MTL::Library* cached = nullptr;
  std::call_once(once, [&]() {
    const std::string src_utf8 = read_metal_source_file(ext_dir);
    NS::String* ns_src = NS::String::string(src_utf8.c_str(), NS::UTF8StringEncoding);
    MTL::CompileOptions* opts = MTL::CompileOptions::alloc()->init();
    CompileOptionsReleaser opts_guard{opts};
    opts->setLanguageVersion(MTL::LanguageVersion3_1);
    auto responds_fn = [](MTL::CompileOptions* o, const char* sel_name) -> bool {
      SEL sel = sel_registerName(sel_name);
      return sel != nullptr &&
             static_cast<bool>(reinterpret_cast<BOOL (*)(id, SEL, SEL)>(objc_msgSend)(
                 reinterpret_cast<id>(o), sel_registerName("respondsToSelector:"), sel));
    };
    auto set_enum_fn = [](MTL::CompileOptions* o, const char* sel_name, std::size_t val) {
      SEL sel = sel_registerName(sel_name);
      reinterpret_cast<void (*)(id, SEL, NS::UInteger)>(objc_msgSend)(
          reinterpret_cast<id>(o), sel, static_cast<NS::UInteger>(val));
    };
    guards::configure_pathb_math_options(opts, responds_fn, set_enum_fn);
    NS::Error* err = nullptr;
    cached = d.mtl_device()->newLibrary(ns_src, opts, &err);
    opts->release();
    opts_guard.ptr = nullptr;
    if (cached == nullptr) {
      const char* msg = err ? err->localizedDescription()->utf8String() : "unknown Metal error";
      throw std::runtime_error(std::string("Path B runtime Metal compile failed: ") + msg);
    }
    g_compile_path = "path_b_runtime_safe_precise";
  });
  return cached;
}
#endif

}  // namespace

std::string resolve_ext_dir() {
  static std::once_flag once;
  static std::string cached_dir;
  std::call_once(once, [&]() {
    if (const char* override_dir = std::getenv("ZIPSR_MLX_METALLIB_DIR")) {
      if (override_dir[0] != '\0') {
        cached_dir = override_dir;
        return;
      }
    }
    Dl_info info{};
    if (dladdr(reinterpret_cast<const void*>(&resolve_ext_dir), &info) != 0 &&
        info.dli_fname != nullptr) {
      cached_dir = std::filesystem::path(info.dli_fname).parent_path().string();
    }
  });
  return cached_dir;
}

std::string compiled_mlx_version() { return ZIPSR_COMPILED_MLX_VERSION; }

std::string metal_compile_path() { return g_compile_path; }

MTL::Library* load_zipsr_metal_library(
    mlx::core::metal::Device& d,
    const std::string& ext_dir) {
  static std::once_flag once;
  static MTL::Library* cached_lib = nullptr;
  std::call_once(once, [&]() {
    const auto metallib_path = std::filesystem::path(ext_dir) / "zipsr_metal.metallib";
    if (std::filesystem::is_regular_file(metallib_path)) {
      cached_lib = d.get_library("zipsr_metal", ext_dir);
      g_compile_path = "path_a_metallib";
      return;
    }
#if defined(__APPLE__) && ZIPSR_ALLOW_RUNTIME_METAL_COMPILE
    cached_lib = compile_path_b_library(d, ext_dir);
#else
    cached_lib = d.get_library("zipsr_metal", ext_dir);
    g_compile_path = "path_a_metallib";
#endif
  });
  return cached_lib;
}

MTL::ComputePipelineState* get_cached_kernel(
    mlx::core::metal::Device& d,
    MTL::Library* lib,
    const char* kernel_name) {
  static std::mutex mu;
  static std::unordered_map<std::string, MTL::ComputePipelineState*> cache;
  std::lock_guard<std::mutex> lock(mu);
  auto it = cache.find(kernel_name);
  if (it != cache.end()) {
    return it->second;
  }
  auto* pso = d.get_kernel(kernel_name, lib);
  cache.emplace(kernel_name, pso);
  return pso;
}

}  // namespace zipsr_mlx
