#include <cstdio>
#include <cuda_runtime.h>

#include <cuda_template/cuda_check.cuh>

int main() {
  int device = 0;
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  std::printf("cuda_template running on GPU 0: %s (CC %d.%d)\n",
              prop.name, prop.major, prop.minor);
  return 0;
}
