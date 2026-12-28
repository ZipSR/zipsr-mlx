cmake_minimum_required(VERSION 3.25)
project(zipsr_mlx_ext LANGUAGES CXX)

include(CheckCXXCompilerFlag)

option(ZIPSR_REQUIRE_CXX26 "Fail configure when -std=c++26/-std=c++2c is unavailable" OFF)
option(ZIPSR_ALLOW_RUNTIME_METAL_COMPILE "Enable Path B runtime Metal safe+precise compilation" ON)
option(ZIPSR_FORCE_RUNTIME_METAL_COMPILE "Skip Xcode metallib compilation and build pure Path B runtime Metal wheel" OFF)
set(ZIPSR_COMPILED_MLX_VERSION "unknown" CACHE STRING "MLX version string used during compilation")
set(MLX_LIB_DIR "" CACHE PATH "Optional MLX shared library directory for RPATH")

set(A2O_CXX_DIALECT_FLAG "")
if(MSVC)
  check_cxx_compiler_flag("/std:c++latest" _ZIPSR_HAS_CXXLATEST)
  if(_ZIPSR_HAS_CXXLATEST)
    set(A2O_CXX_DIALECT_FLAG "/std:c++latest")
  endif()
else()
  check_cxx_compiler_flag("-std=c++26" _ZIPSR_HAS_CXX26)
  if(_ZIPSR_HAS_CXX26)
    set(A2O_CXX_DIALECT_FLAG "-std=c++26")
  else()
    check_cxx_compiler_flag("-std=c++2c" _ZIPSR_HAS_CXX2C)
    if(_ZIPSR_HAS_CXX2C)
      set(A2O_CXX_DIALECT_FLAG "-std=c++2c")
    endif()
  endif()
endif()

if(NOT A2O_CXX_DIALECT_FLAG)
  if(ZIPSR_REQUIRE_CXX26)
    message(FATAL_ERROR "ZIPSR_REQUIRE_CXX26=ON but compiler lacks -std=c++26 / -std=c++2c")
  endif()
  set(A2O_CXX_DIALECT_FLAG "-std=c++20")
  message(WARNING "Host compiler lacks C++26/c++2c; falling back to ${A2O_CXX_DIALECT_FLAG}")
endif()

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)
find_package(MLX CONFIG REQUIRED)

nanobind_add_module(
  zipsr_mlx_ext
  NB_STATIC
  NB_DOMAIN mlx
  zipsr_primitive_common.cpp
  zipsr_metal_library.cpp
  zipsr_adamw_primitive.cpp
  zipsr_batch_primitive.cpp
  zipsr_muon_primitive.cpp
  zipsr_muon_ext_primitive.cpp
  zipsr_muon_lazy_primitive.cpp
  zipsr_emb_rowv_primitive.cpp
  zipsr_emb_lazy_primitive.cpp
  bindings.cpp
)

# [BG-R1-2]: Must stay AFTER nanobind_add_module(...) so nanobind's default cxx_std_17 cannot downgrade CXX.
target_compile_options(zipsr_mlx_ext PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${A2O_CXX_DIALECT_FLAG}>)
target_compile_definitions(
  zipsr_mlx_ext
  PRIVATE
    ZIPSR_ALLOW_RUNTIME_METAL_COMPILE=$<BOOL:${ZIPSR_ALLOW_RUNTIME_METAL_COMPILE}>
    ZIPSR_COMPILED_MLX_VERSION="${ZIPSR_COMPILED_MLX_VERSION}"
)

target_include_directories(zipsr_mlx_ext PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
if(DEFINED MLX_INCLUDE_DIRS)
  target_include_directories(zipsr_mlx_ext SYSTEM PRIVATE ${MLX_INCLUDE_DIRS})
endif()
if(DEFINED nanobind_INCLUDE_DIRS)
  target_include_directories(zipsr_mlx_ext SYSTEM PRIVATE ${nanobind_INCLUDE_DIRS})
endif()
target_link_libraries(zipsr_mlx_ext PRIVATE mlx)

if(APPLE)
  set(_ZIPSR_RPATHS "@loader_path;@loader_path/../../mlx/lib")
  if(MLX_LIB_DIR)
    list(APPEND _ZIPSR_RPATHS "${MLX_LIB_DIR}")
  endif()
  set_target_properties(
    zipsr_mlx_ext
    PROPERTIES
      MACOSX_RPATH ON
      BUILD_RPATH "${_ZIPSR_RPATHS}"
      INSTALL_RPATH "${_ZIPSR_RPATHS}"
  )
  target_link_libraries(zipsr_mlx_ext PRIVATE "-framework Metal" "-framework Foundation" objc)
  set(METAL_SRC "${CMAKE_CURRENT_SOURCE_DIR}/../zipsr_metal.metal")
  set(METAL_EMB_SRC "${CMAKE_CURRENT_SOURCE_DIR}/../zipsr_metal_emb.metal")
  set(METAL_EXT_SRC "${CMAKE_CURRENT_SOURCE_DIR}/../zipsr_metal_ext.metal")
  set(METAL_MUON_WB_SRC "${CMAKE_CURRENT_SOURCE_DIR}/../zipsr_metal_muon_wb.metal")
  set(METAL_BUNDLE "${CMAKE_CURRENT_BINARY_DIR}/zipsr_metal_bundle.metal")
  set(METAL_AIR "${CMAKE_CURRENT_BINARY_DIR}/zipsr_metal.air")
  set(METAL_LIB "${CMAKE_CURRENT_BINARY_DIR}/zipsr_metal.metallib")
  set(METAL_COMPILE_FLAGS
    -std=metal3.1
    -fmath-mode=safe
    -fmath-floating-point-functions=precise
    -mmacosx-version-min=14.0
  )
  list(FIND METAL_COMPILE_FLAGS "-fmath-mode=safe" _ZIPSR_SAFE_MATH_IDX)
  if(_ZIPSR_SAFE_MATH_IDX EQUAL -1)
    message(FATAL_ERROR "METAL_COMPILE_FLAGS must contain -fmath-mode=safe")
  endif()
  execute_process(
    COMMAND xcrun -sdk macosx --find metal
    RESULT_VARIABLE _ZIPSR_XCRUN_METAL_RC
    OUTPUT_QUIET
    ERROR_QUIET
  )
  execute_process(
    COMMAND xcrun -sdk macosx --find metallib
    RESULT_VARIABLE _ZIPSR_XCRUN_METALLIB_RC
    OUTPUT_QUIET
    ERROR_QUIET
  )
  if(NOT ZIPSR_FORCE_RUNTIME_METAL_COMPILE AND _ZIPSR_XCRUN_METAL_RC EQUAL 0 AND _ZIPSR_XCRUN_METALLIB_RC EQUAL 0)
    message(STATUS "ZipSR-MLX: Path A enabled (Xcode metal/metallib CLI found)")
    set(_ZIPSR_PROBE_SRC "${CMAKE_CURRENT_BINARY_DIR}/_zipsr_metal_flag_probe.metal")
    set(_ZIPSR_PROBE_AIR "${CMAKE_CURRENT_BINARY_DIR}/_zipsr_metal_flag_probe.air")
    file(WRITE "${_ZIPSR_PROBE_SRC}" "kernel void _zipsr_probe() {}\n")
    set(_ZIPSR_METAL_CLI_FLAGS "")
    execute_process(
      COMMAND xcrun -sdk macosx metal ${METAL_COMPILE_FLAGS} -c "${_ZIPSR_PROBE_SRC}" -o "${_ZIPSR_PROBE_AIR}"
      RESULT_VARIABLE _ZIPSR_MFLAG_RC
      OUTPUT_QUIET ERROR_QUIET
    )
    if(_ZIPSR_MFLAG_RC EQUAL 0)
      set(_ZIPSR_METAL_CLI_FLAGS ${METAL_COMPILE_FLAGS})
    else()
      set(_ZIPSR_MFLAGS_ALT -std=metal3.1 -fmetal-math-mode=safe -fmetal-math-floating-point-functions=precise -mmacosx-version-min=14.0)
      execute_process(
        COMMAND xcrun -sdk macosx metal ${_ZIPSR_MFLAGS_ALT} -c "${_ZIPSR_PROBE_SRC}" -o "${_ZIPSR_PROBE_AIR}"
        RESULT_VARIABLE _ZIPSR_MFLAG_RC
        OUTPUT_QUIET ERROR_QUIET
      )
      if(_ZIPSR_MFLAG_RC EQUAL 0)
        set(_ZIPSR_METAL_CLI_FLAGS ${_ZIPSR_MFLAGS_ALT})
      else()
        set(_ZIPSR_MFLAGS_SAFE_FALLBACK -std=metal3.1 -fno-fast-math -mmacosx-version-min=14.0)
        execute_process(
          COMMAND xcrun -sdk macosx metal ${_ZIPSR_MFLAGS_SAFE_FALLBACK} -c "${_ZIPSR_PROBE_SRC}" -o "${_ZIPSR_PROBE_AIR}"
          RESULT_VARIABLE _ZIPSR_MFLAG_RC
          OUTPUT_QUIET ERROR_QUIET
        )
        if(_ZIPSR_MFLAG_RC EQUAL 0)
          set(_ZIPSR_METAL_CLI_FLAGS ${_ZIPSR_MFLAGS_SAFE_FALLBACK})
        else()
          message(FATAL_ERROR "Xcode metal CLI rejected all safe Metal 3.1 flag sets")
        endif()
      endif()
    endif()
    file(REMOVE "${_ZIPSR_PROBE_SRC}" "${_ZIPSR_PROBE_AIR}")
    message(STATUS "ZipSR-MLX: Path A metal CLI flags = ${_ZIPSR_METAL_CLI_FLAGS}")
    add_custom_command(
      OUTPUT "${METAL_BUNDLE}"
      COMMAND ${CMAKE_COMMAND} -E cat "${METAL_SRC}" "${METAL_EMB_SRC}" "${METAL_EXT_SRC}" "${METAL_MUON_WB_SRC}" > "${METAL_BUNDLE}"
      DEPENDS "${METAL_SRC}" "${METAL_EMB_SRC}" "${METAL_EXT_SRC}" "${METAL_MUON_WB_SRC}"
      COMMENT "Bundling zipsr_metal.metal + zipsr_metal_emb.metal + zipsr_metal_ext.metal + zipsr_metal_muon_wb.metal"
    )
    add_custom_command(
      OUTPUT "${METAL_AIR}"
      COMMAND xcrun -sdk macosx metal ${_ZIPSR_METAL_CLI_FLAGS} -c "${METAL_BUNDLE}" -o "${METAL_AIR}"
      DEPENDS "${METAL_BUNDLE}"
      COMMENT "Compiling Metal 3.1 AIR with probed safe math flags"
    )
    add_custom_command(
      OUTPUT "${METAL_LIB}"
      COMMAND xcrun -sdk macosx metallib "${METAL_AIR}" -o "${METAL_LIB}"
      DEPENDS "${METAL_AIR}"
      COMMENT "Linking colocated Metal 3.1 library zipsr_metal.metallib"
    )
    add_custom_target(zipsr_metallib ALL DEPENDS "${METAL_LIB}")
    add_dependencies(zipsr_mlx_ext zipsr_metallib)
    add_custom_command(
      TARGET zipsr_mlx_ext POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different "${METAL_LIB}" "$<TARGET_FILE_DIR:zipsr_mlx_ext>/zipsr_metal.metallib"
      COMMENT "Copying zipsr_metal.metallib alongside zipsr_mlx_ext"
    )
  elseif(ZIPSR_ALLOW_RUNTIME_METAL_COMPILE)
    message(STATUS "ZipSR-MLX: Xcode metal/metallib unavailable; using Xcode-free Path B runtime Metal compile")
    add_custom_command(
      TARGET zipsr_mlx_ext POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different "${METAL_SRC}" "$<TARGET_FILE_DIR:zipsr_mlx_ext>/zipsr_metal.metal"
      COMMAND ${CMAKE_COMMAND} -E copy_if_different "${METAL_EMB_SRC}" "$<TARGET_FILE_DIR:zipsr_mlx_ext>/zipsr_metal_emb.metal"
      COMMAND ${CMAKE_COMMAND} -E copy_if_different "${METAL_EXT_SRC}" "$<TARGET_FILE_DIR:zipsr_mlx_ext>/zipsr_metal_ext.metal"
      COMMAND ${CMAKE_COMMAND} -E copy_if_different "${METAL_MUON_WB_SRC}" "$<TARGET_FILE_DIR:zipsr_mlx_ext>/zipsr_metal_muon_wb.metal"
      COMMENT "Copying Metal 3.1 sources for Path B runtime safe+precise compilation"
    )
  else()
    message(FATAL_ERROR "Xcode metal/metallib CLI unavailable and ZIPSR_ALLOW_RUNTIME_METAL_COMPILE=OFF")
  endif()
endif()
