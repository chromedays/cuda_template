#include <algorithm>

#include <cuda_template/reduction.cuh>
#include <cuda_template/cuda_check.cuh>

namespace cuda_template {

namespace {

// kBlockSize MUST be a power of two for the shared-memory reduction tree.
constexpr int kBlockSize = 256;

// Cap on first-pass blocks. Keeps the partials buffer small and — since
// kMaxGrid == kBlockSize — lets the second pass reduce all partials in a
// single block.
constexpr int kMaxGrid = 256;

// Each block accumulates a per-thread partial via a grid-stride loop, then
// reduces the block's partials in shared memory to a single float written
// to `out[blockIdx.x]`. Shared memory is sized to `blockDim.x * sizeof(float)`
// at launch time.
__global__ void reduce_sum_kernel(const float* in, float* out, int n) {
  extern __shared__ float sdata[];

  int tid = threadIdx.x;
  int gidx = blockIdx.x * blockDim.x + tid;
  int gstride = blockDim.x * gridDim.x;

  // Grid-stride accumulation: handles arbitrary n with a bounded grid.
  // Threads whose gidx >= n leave sum at 0, which is the identity for addition.
  float sum = 0.0f;
  for (int i = gidx; i < n; i += gstride) {
    sum += in[i];
  }
  sdata[tid] = sum;
  __syncthreads();

  // Sequential-addressing shared-memory reduction (no bank conflicts).
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      sdata[tid] += sdata[tid + stride];
    }
    __syncthreads();
  }

  if (tid == 0) {
    out[blockIdx.x] = sdata[0];
  }
}

}  // namespace

void launch_sum_reduce(const float* d_in, float* d_out, int n,
                       cudaStream_t stream) {
  if (n <= 0) {
    CUDA_CHECK(cudaMemsetAsync(d_out, 0, sizeof(float), stream));
    return;
  }

  int blocks_needed = (n + kBlockSize - 1) / kBlockSize;
  int grid = std::min(blocks_needed, kMaxGrid);

  if (grid == 1) {
    // A single block covers all n elements via its grid-stride loop.
    reduce_sum_kernel<<<1, kBlockSize, kBlockSize * sizeof(float), stream>>>(
        d_in, d_out, n);
    CUDA_CHECK_LAST();
    return;
  }

  // Two-pass reduction. First pass produces `grid` partials; second pass
  // reduces those partials to a single float in d_out. Because
  // grid <= kMaxGrid == kBlockSize, the second pass always fits in one block.
  // The two kernels read and write disjoint buffers, so there is no in-place
  // hazard.
  float* d_partials = nullptr;
  CUDA_CHECK(cudaMallocAsync(&d_partials,
                             static_cast<std::size_t>(grid) * sizeof(float),
                             stream));

  reduce_sum_kernel<<<grid, kBlockSize, kBlockSize * sizeof(float), stream>>>(
      d_in, d_partials, n);
  CUDA_CHECK_LAST();

  reduce_sum_kernel<<<1, kBlockSize, kBlockSize * sizeof(float), stream>>>(
      d_partials, d_out, grid);
  CUDA_CHECK_LAST();

  CUDA_CHECK(cudaFreeAsync(d_partials, stream));
}

}  // namespace cuda_template
