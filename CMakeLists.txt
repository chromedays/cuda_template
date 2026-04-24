# Default GPU architecture to the one present on the build machine
# unless the user has explicitly overridden it on the configure line.
# Must come before project() so CMake picks it up during CUDA toolchain detection.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

cmake_minimum_required(VERSION 3.24)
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
