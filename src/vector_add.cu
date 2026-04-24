#include <cuda_template/vector_add.cuh>
#include <cuda_template/cuda_check.cuh>

namespace cuda_template {

namespace {

__global__ void vector_add_kernel(const float* a, const float* b, float* c,
                                  int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    c[idx] = a[idx] + b[idx];
  }
}

}  // namespace

void launch_vector_add(const float* a, const float* b, float* c, int n,
                       cudaStream_t stream) {
  if (n <= 0) return;
  constexpr int block_size = 256;
  int grid = (n + block_size - 1) / block_size;
  vector_add_kernel<<<grid, block_size, 0, stream>>>(a, b, c, n);
  CUDA_CHECK_LAST();
}

}  // namespace cuda_template
