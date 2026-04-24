#include <cstdio>
#include <cuda_runtime.h>

int main() {
  int device = 0;
  cudaDeviceProp prop{};
  cudaError_t err = cudaGetDeviceProperties(&prop, device);
  if (err != cudaSuccess) {
    std::fprintf(stderr, "cudaGetDeviceProperties failed: %s\n",
                 cudaGetErrorString(err));
    return 1;
  }
  std::printf("cuda_template running on GPU 0: %s (CC %d.%d)\n",
              prop.name, prop.major, prop.minor);
  return 0;
}
