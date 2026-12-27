cmake_minimum_required(VERSION 3.25)
project(zipsr_mlx_ext LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)
find_package(MLX CONFIG REQUIRED)

nanobind_add_module(
  zipsr_mlx_ext
  NB_STATIC
  zipsr_mlx_primitive.cpp
  bindings.cpp
)

target_include_directories(zipsr_mlx_ext PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(zipsr_mlx_ext PRIVATE mlx)

# Compile Metal 3.1 shader library alongside the Python extension on macOS.
# Enforces -fmath-mode=safe to guarantee IEEE-754 NaN/+-0/0-bit SHA-256 parity (D-3).
if(APPLE)
  target_link_libraries(zipsr_mlx_ext PRIVATE "-framework Metal" "-framework Foundation" objc)
  set(METAL_SRC "${CMAKE_CURRENT_SOURCE_DIR}/../../kernels/zipsr_metal.metal")
  set(METAL_AIR "${CMAKE_CURRENT_BINARY_DIR}/zipsr_metal.air")
  set(METAL_LIB "$<TARGET_FILE_DIR:zipsr_mlx_ext>/zipsr_metal.metallib")
  set(METAL_COMPILE_FLAGS -std=metal3.1 -fmath-mode=safe)
  list(FIND METAL_COMPILE_FLAGS "-fmath-mode=safe" _ZIPSR_SAFE_MATH_IDX)
  if(_ZIPSR_SAFE_MATH_IDX EQUAL -1)
    message(FATAL_ERROR "METAL_COMPILE_FLAGS must contain -fmath-mode=safe")
  endif()
  add_custom_command(
    OUTPUT "${METAL_AIR}"
    COMMAND xcrun -sdk macosx metal -std=metal3.1 -fmath-mode=safe -c "${METAL_SRC}" -o "${METAL_AIR}"
    DEPENDS "${METAL_SRC}"
    COMMENT "Compiling Metal 3.1 AIR with -fmath-mode=safe"
  )
  add_custom_command(
    OUTPUT "${METAL_LIB}"
    COMMAND xcrun -sdk macosx metallib "${METAL_AIR}" -o "${METAL_LIB}"
    DEPENDS "${METAL_AIR}"
    COMMENT "Linking colocated Metal 3.1 library zipsr_metal.metallib"
  )
  add_custom_target(zipsr_metallib ALL DEPENDS "${METAL_LIB}")
  add_dependencies(zipsr_mlx_ext zipsr_metallib)
endif()
