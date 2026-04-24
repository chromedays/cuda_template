#include <cstdio>
#include <vector>
#include <cuda_runtime.h>

#include <cuda_template/cuda_check.cuh>
#include <cuda_template/reduction.cuh>
#include <cuda_template/vector_add.cuh>

int main() {
  int device = 0;
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  std::printf("cuda_template running on GPU 0: %s (CC %d.%d)\n",
              prop.name, prop.major, prop.minor);

  constexpr int n = 1 << 20;  // 1,048,576 floats
  const std::size_t bytes = static_cast<std::size_t>(n) * sizeof(float);

  std::vector<float> h_a(n, 1.0f);
  std::vector<float> h_b(n, 2.0f);

  float* d_a = nullptr;
  float* d_b = nullptr;
  float* d_c = nullptr;
  float* d_sum = nullptr;
  CUDA_CHECK(cudaMalloc(&d_a, bytes));
  CUDA_CHECK(cudaMalloc(&d_b, bytes));
  CUDA_CHECK(cudaMalloc(&d_c, bytes));
  CUDA_CHECK(cudaMalloc(&d_sum, sizeof(float)));

  CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice));

  cuda_template::launch_vector_add(d_a, d_b, d_c, n);
  cuda_template::launch_sum_reduce(d_c, d_sum, n);
  CUDA_CHECK(cudaDeviceSynchronize());

  float sum = 0.0f;
  CUDA_CHECK(cudaMemcpy(&sum, d_sum, sizeof(float), cudaMemcpyDeviceToHost));
  std::printf("sum_reduce: %.1f (expected %.1f)\n",
              sum, 3.0f * static_cast<float>(n));

  CUDA_CHECK(cudaFree(d_sum));
  CUDA_CHECK(cudaFree(d_c));
  CUDA_CHECK(cudaFree(d_b));
  CUDA_CHECK(cudaFree(d_a));
  return 0;
}
