cmake_minimum_required(VERSION 3.26)
project(tf_fused_rmsnorm LANGUAGES CXX)

find_package(Python REQUIRED COMPONENTS Interpreter)
include(cmake/DetectTensorFlow.cmake)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)

set(TF_CUSTOM_OP_ENABLE_CUDA "$ENV{TF_CUSTOM_OP_ENABLE_CUDA}" CACHE STRING "Build CUDA kernels (ON/OFF)")
if(NOT TF_CUSTOM_OP_ENABLE_CUDA)
  set(TF_CUSTOM_OP_ENABLE_CUDA OFF)
endif()
if(DEFINED ENV{TF_CUSTOM_OP_BUILD_TYPE})
  set(CMAKE_BUILD_TYPE "$ENV{TF_CUSTOM_OP_BUILD_TYPE}" CACHE STRING "Build type" FORCE)
endif()
if(CMAKE_BUILD_TYPE STREQUAL "ASAN")
  if(TF_CUSTOM_OP_ENABLE_CUDA)
    message(FATAL_ERROR "ASAN/UBSAN developer mode is CPU-only")
  endif()
  add_compile_options(-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(OP_SOURCES
  cpp/ops/fused_masked_rmsnorm_ops.cc
  cpp/kernels/fused_masked_rmsnorm_cpu.cc
  cpp/kernels/fused_masked_rmsnorm_grad_cpu.cc)

if(TF_CUSTOM_OP_ENABLE_CUDA)
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "CUDA custom-op builds are supported on Linux only")
  endif()
  enable_language(CUDA)
  if(NOT CMAKE_CUDA_COMPILER)
    message(FATAL_ERROR "TF_CUSTOM_OP_ENABLE_CUDA=ON but nvcc was not found")
  endif()
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  if(DEFINED ENV{TF_CUSTOM_OP_CUDA_ARCHITECTURES})
    set(CMAKE_CUDA_ARCHITECTURES "$ENV{TF_CUSTOM_OP_CUDA_ARCHITECTURES}")
  endif()
  list(APPEND OP_SOURCES
    cpp/kernels/fused_masked_rmsnorm_gpu.cu.cc
    cpp/kernels/fused_masked_rmsnorm_grad_gpu.cu.cc)
  set_source_files_properties(
    cpp/kernels/fused_masked_rmsnorm_gpu.cu.cc
    cpp/kernels/fused_masked_rmsnorm_grad_gpu.cu.cc
    PROPERTIES LANGUAGE CUDA)
endif()

add_library(_fused_masked_rmsnorm_ops MODULE ${OP_SOURCES})
target_include_directories(_fused_masked_rmsnorm_ops PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cpp)
target_compile_options(_fused_masked_rmsnorm_ops PRIVATE ${TF_COMPILE_FLAGS})
target_link_options(_fused_masked_rmsnorm_ops PRIVATE ${TF_LINK_FLAGS})
if(TF_CUSTOM_OP_ENABLE_CUDA)
  target_compile_definitions(_fused_masked_rmsnorm_ops PRIVATE GOOGLE_CUDA=1 EIGEN_USE_GPU=1)
  set_target_properties(_fused_masked_rmsnorm_ops PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
endif()
if(UNIX)
  target_link_options(_fused_masked_rmsnorm_ops PRIVATE "-Wl,--no-undefined")
endif()
set_target_properties(_fused_masked_rmsnorm_ops PROPERTIES PREFIX "" SUFFIX "${CMAKE_SHARED_MODULE_SUFFIX}")

set(BUILD_HAS_CUDA ${TF_CUSTOM_OP_ENABLE_CUDA})
set(BUILD_CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}")
configure_file(src/tf_fused_rmsnorm/build_metadata.py.in
               ${CMAKE_CURRENT_BINARY_DIR}/build_metadata.py @ONLY)
install(TARGETS _fused_masked_rmsnorm_ops LIBRARY DESTINATION tf_fused_rmsnorm)
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/build_metadata.py DESTINATION tf_fused_rmsnorm)
