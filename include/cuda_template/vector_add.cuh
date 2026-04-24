#pragma once

#include <cuda_runtime.h>

namespace cuda_template {

// c[i] = a[i] + b[i] for i in [0, n). All pointers are device memory.
// stream = 0 (the default stream) is fine for simple single-stream usage.
void launch_vector_add(const float* a, const float* b, float* c, int n,
                       cudaStream_t stream = 0);

}  // namespace cuda_template
