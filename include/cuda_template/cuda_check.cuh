#pragma once

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(expr)                                                   \
  do {                                                                     \
    cudaError_t _e = (expr);                                               \
    if (_e != cudaSuccess) {                                               \
      std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n",                 \
                   cudaGetErrorName(_e), __FILE__, __LINE__,               \
                   cudaGetErrorString(_e));                                \
      std::abort();                                                        \
    }                                                                      \
  } while (0)

// Call after a kernel launch to surface launch/async errors.
#define CUDA_CHECK_LAST() CUDA_CHECK(cudaGetLastError())
