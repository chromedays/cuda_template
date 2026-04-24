cmake_minimum_required(VERSION 3.20)

# Default GPU architecture to the one present on the build machine. The
# "native" keyword requires CMake >= 3.24; on older CMake the user must pass
# -DCMAKE_CUDA_ARCHITECTURES=<sm> explicitly. Must come before project() so
# CMake picks it up during CUDA toolchain detection.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
    set(CMAKE_CUDA_ARCHITECTURES native)
  else()
    message(FATAL_ERROR
      "CMake ${CMAKE_VERSION} does not support CMAKE_CUDA_ARCHITECTURES=native. "
      "Pass -DCMAKE_CUDA_ARCHITECTURES=<sm> (e.g. 86) or upgrade to CMake >= 3.24.")
  endif()
endif()

project(cuda_template LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

add_executable(cuda_template
  src/main.cu
  src/vector_add.cu
  src/reduction.cu
)
target_include_directories(cuda_template PUBLIC include)
