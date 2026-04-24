#pragma once

#include <cuda_runtime.h>

namespace cuda_template {

// Reduces n floats from d_in to a single sum written to d_out[0].
// d_in must have n elements; d_out must have at least 1 element.
// Internally performs a two-pass block reduction over a scratch buffer.
void launch_sum_reduce(const float* d_in, float* d_out, int n,
                       cudaStream_t stream = 0);

}  // namespace cuda_template
