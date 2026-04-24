# cuda_template Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce a lean, Linux-only CUDA C++ starter project — CMake build, two sample kernels (`vector_add` and a two-pass sum `reduction`), a `CUDA_CHECK` error helper, and a minimal README.

**Architecture:** Single CMake executable named `cuda_template`. Public launchers declared in `include/cuda_template/*.cuh`; `__global__` kernels and launch wrappers defined in `src/*.cu`. `main.cu` drives the sample end-to-end: vector_add, then sum-reduce, print the scalar result. No dependencies beyond the CUDA Runtime.

**Tech Stack:** CUDA ≥ 12.0, CMake ≥ 3.24, C++17, Linux, NVCC + host C++ compiler.

**Non-goals (from spec, do not add):** no tests, no clang-format/clang-tidy, no benchmarks, no `.gitignore`/Dockerfile/devcontainer/`.vscode/`, no Windows/macOS support, no Python bindings, no install/export rules, no RAII device-memory wrappers.

**Verification strategy:** The spec explicitly excludes a test framework. Each task verifies via build + run + expected stdout. The only success claim allowed is direct observation of the program's output; if a task cannot be run (e.g. no GPU on the machine), stop and report it rather than assuming success.

---

### File Structure

| File | Responsibility |
|------|---------------|
| `CMakeLists.txt` | Project declaration, C++/CUDA standards, default `native` arch, single `cuda_template` executable. |
| `include/cuda_template/cuda_check.cuh` | `CUDA_CHECK(expr)` and `CUDA_CHECK_LAST()` macros. Aborts on failure. |
| `include/cuda_template/vector_add.cuh` | Declaration: `void launch_vector_add(...)` inside `namespace cuda_template`. |
| `src/vector_add.cu` | `__global__ vector_add_kernel` + `launch_vector_add` implementation. |
| `include/cuda_template/reduction.cuh` | Declaration: `void launch_sum_reduce(...)` inside `namespace cuda_template`. |
| `src/reduction.cu` | Two-pass block reduction: `__global__ reduce_sum_kernel` + `launch_sum_reduce`. |
| `src/main.cu` | Allocates buffers, fills inputs (1.0, 2.0), runs vector_add, runs sum_reduce, prints result. |
| `README.md` | Requirements, build/run, "using as a starter" instructions. |

---

### Task 1: CMake scaffold with trivial `main.cu`

Establish the build system and confirm it produces a runnable CUDA binary before adding any kernels.

**Files:**
- Create: `CMakeLists.txt`
- Create: `src/main.cu`

- [ ] **Step 1: Write `CMakeLists.txt`**

```cmake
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
)
target_include_directories(cuda_template PUBLIC include)
```

- [ ] **Step 2: Write a trivial `src/main.cu` that prints the device name**

```cpp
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
```

- [ ] **Step 3: Configure the build**

Run:
```bash
cmake -S . -B build
```

Expected: configure succeeds, output ends with `-- Configuring done` and `-- Generating done`. No errors. The CUDA compiler and host compiler should both be detected.

- [ ] **Step 4: Build**

Run:
```bash
cmake --build build -j
```

Expected: compiles `main.cu.o` and links `cuda_template` with no errors.

- [ ] **Step 5: Run and verify output**

Run:
```bash
./build/cuda_template
```

Expected: one line of output matching `cuda_template running on GPU 0: <device name> (CC <major>.<minor>)` — for example `cuda_template running on GPU 0: NVIDIA GeForce RTX 4090 (CC 8.9)`. Exit status 0.

If no GPU is available on the build machine, `cudaGetDeviceProperties` will fail and print the error. Do NOT proceed to Task 2 in that case — stop and report.

- [ ] **Step 6: Commit**

```bash
git add CMakeLists.txt src/main.cu
git commit -m "feat: CMake scaffold with CUDA runtime smoke test"
```

---

### Task 2: `CUDA_CHECK` error-handling helper

Add the error macros and switch `main.cu` over to using them.

**Files:**
- Create: `include/cuda_template/cuda_check.cuh`
- Modify: `src/main.cu` (replace inline error check with `CUDA_CHECK`)

- [ ] **Step 1: Write `include/cuda_template/cuda_check.cuh`**

```cpp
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
```

- [ ] **Step 2: Rewrite `src/main.cu` to use `CUDA_CHECK`**

Replace the full contents of `src/main.cu` with:

```cpp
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
```

- [ ] **Step 3: Rebuild and run**

Run:
```bash
cmake --build build -j && ./build/cuda_template
```

Expected: build succeeds; output is unchanged from Task 1 (same device line, exit 0). The header is `#include`d via the `include/` directory added to the target in Task 1.

- [ ] **Step 4: Commit**

```bash
git add include/cuda_template/cuda_check.cuh src/main.cu
git commit -m "feat: add CUDA_CHECK / CUDA_CHECK_LAST error helpers"
```

---

### Task 3: `vector_add` kernel

Add the first real kernel end-to-end: header, implementation, wire into `main.cu`, verify `c[0] == 3.0f`.

**Files:**
- Create: `include/cuda_template/vector_add.cuh`
- Create: `src/vector_add.cu`
- Modify: `CMakeLists.txt` (add `src/vector_add.cu` to the target)
- Modify: `src/main.cu` (allocate buffers, call launcher, spot-check result)

- [ ] **Step 1: Write `include/cuda_template/vector_add.cuh`**

```cpp
#pragma once

#include <cuda_runtime.h>

namespace cuda_template {

// c[i] = a[i] + b[i] for i in [0, n). All pointers are device memory.
// stream = 0 (the default stream) is fine for simple single-stream usage.
void launch_vector_add(const float* a, const float* b, float* c, int n,
                       cudaStream_t stream = 0);

}  // namespace cuda_template
```

- [ ] **Step 2: Write `src/vector_add.cu`**

```cpp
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
```

- [ ] **Step 3: Add `src/vector_add.cu` to the executable**

Modify `CMakeLists.txt`. Replace:

```cmake
add_executable(cuda_template
  src/main.cu
)
```

with:

```cmake
add_executable(cuda_template
  src/main.cu
  src/vector_add.cu
)
```

- [ ] **Step 4: Rewrite `src/main.cu` to exercise vector_add**

Replace the full contents of `src/main.cu` with:

```cpp
#include <cstdio>
#include <vector>
#include <cuda_runtime.h>

#include <cuda_template/cuda_check.cuh>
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
  CUDA_CHECK(cudaMalloc(&d_a, bytes));
  CUDA_CHECK(cudaMalloc(&d_b, bytes));
  CUDA_CHECK(cudaMalloc(&d_c, bytes));

  CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice));

  cuda_template::launch_vector_add(d_a, d_b, d_c, n);
  CUDA_CHECK(cudaDeviceSynchronize());

  // Spot-check the first element to confirm the kernel ran.
  float first = 0.0f;
  CUDA_CHECK(cudaMemcpy(&first, d_c, sizeof(float), cudaMemcpyDeviceToHost));
  std::printf("vector_add: c[0] = %.1f (expected 3.0)\n", first);

  CUDA_CHECK(cudaFree(d_c));
  CUDA_CHECK(cudaFree(d_b));
  CUDA_CHECK(cudaFree(d_a));
  return 0;
}
```

- [ ] **Step 5: Rebuild and run**

Run:
```bash
cmake --build build -j && ./build/cuda_template
```

Expected output (two lines, exit 0):
```
cuda_template running on GPU 0: <device name> (CC X.Y)
vector_add: c[0] = 3.0 (expected 3.0)
```

If `c[0]` is anything other than `3.0`, the kernel is wrong — do not commit. Debug before proceeding.

- [ ] **Step 6: Commit**

```bash
git add CMakeLists.txt include/cuda_template/vector_add.cuh src/vector_add.cu src/main.cu
git commit -m "feat: add vector_add kernel and launcher"
```

---

### Task 4: `sum_reduce` kernel (two-pass block reduction)

Add the reduction end-to-end, wire into `main.cu`, and verify the full-pipeline sum equals `3.0f * n`.

**Files:**
- Create: `include/cuda_template/reduction.cuh`
- Create: `src/reduction.cu`
- Modify: `CMakeLists.txt` (add `src/reduction.cu` to the target)
- Modify: `src/main.cu` (call reduction after vector_add, print sum)

- [ ] **Step 1: Write `include/cuda_template/reduction.cuh`**

```cpp
#pragma once

#include <cuda_runtime.h>

namespace cuda_template {

// Reduces n floats from d_in to a single sum written to d_out[0].
// d_in must have n elements; d_out must have at least 1 element.
// Internally performs a two-pass block reduction over a scratch buffer.
void launch_sum_reduce(const float* d_in, float* d_out, int n,
                       cudaStream_t stream = 0);

}  // namespace cuda_template
```

- [ ] **Step 2: Write `src/reduction.cu`**

```cpp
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
```

Notes for the engineer:
- `cudaMallocAsync` / `cudaFreeAsync` require CUDA 11.2+ and a compute capability ≥ 6.0 GPU with the default stream-ordered memory pool. Both are satisfied by the spec (CUDA ≥ 12.0, `native` arch).
- For the sample `n = 1<<20 = 1,048,576`: `blocks_needed = 4096`, clamped to `grid = 256`. First pass: 256 blocks, each thread grid-strides through ~16 elements, producing 256 partials. Second pass: 1 block of 256 threads reduces the 256 partials. Two kernel launches total.
- `kBlockSize` must be a power of two for the shared-memory reduction tree. `kMaxGrid` must be `<= kBlockSize` so the single-block second pass fits.

- [ ] **Step 3: Add `src/reduction.cu` to the executable**

Modify `CMakeLists.txt`. Replace:

```cmake
add_executable(cuda_template
  src/main.cu
  src/vector_add.cu
)
```

with:

```cmake
add_executable(cuda_template
  src/main.cu
  src/vector_add.cu
  src/reduction.cu
)
```

- [ ] **Step 4: Rewrite `src/main.cu` to drive the full pipeline**

Replace the full contents of `src/main.cu` with:

```cpp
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
```

- [ ] **Step 5: Rebuild and run**

Run:
```bash
cmake --build build -j && ./build/cuda_template
```

Expected output (two lines, exit 0):
```
cuda_template running on GPU 0: <device name> (CC X.Y)
sum_reduce: 3145728.0 (expected 3145728.0)
```

The magic number: `3.0f * (1 << 20) = 3.0f * 1048576 = 3145728.0f`. `float` has enough precision to represent this exactly, so the print should match to the decimal.

If the sum is wrong (not `3145728.0`), debug before committing. Common culprits: off-by-one in the reduction loop, wrong shared memory size, not handling `remaining > kBlockSize` correctly.

- [ ] **Step 6: Commit**

```bash
git add CMakeLists.txt include/cuda_template/reduction.cuh src/reduction.cu src/main.cu
git commit -m "feat: add sum_reduce kernel and full-pipeline main"
```

---

### Task 5: README

Short and focused — three sections, no fluff.

**Files:**
- Create: `README.md`

- [ ] **Step 1: Write `README.md`**

```markdown
# cuda_template

A minimal CUDA C++ starter: CMake build, a couple of sample kernels, and a tiny error-check helper. Linux only.

## Requirements

- Linux
- CUDA Toolkit ≥ 12.0
- CMake ≥ 3.24
- A C++17 host compiler (GCC or Clang)
- An NVIDIA GPU visible to `nvidia-smi` (the default build targets the current machine's compute capability)

## Build and run

```sh
cmake -S . -B build
cmake --build build -j
./build/cuda_template
```

Expected output:

```
cuda_template running on GPU 0: <your device> (CC X.Y)
sum_reduce: 3145728.0 (expected 3145728.0)
```

To target a specific GPU architecture instead of the build machine's GPU:

```sh
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=86
```

## Using this as a starter

1. Rename `project(cuda_template ...)` in `CMakeLists.txt`. Rename the `cuda_template` namespace and the `include/cuda_template/` directory to match.
2. Replace the sample kernels in `src/` and `include/cuda_template/` with your own. Keep the header-declares-launcher / source-defines-kernel split.
```

- [ ] **Step 2: Verify the README renders as expected**

Run:
```bash
cat README.md
```

Eyeball it: three `##` sections (Requirements, Build and run, Using this as a starter), code blocks render as fenced, no leftover placeholders.

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "docs: add README with build, run, and starter instructions"
```

---

## Final Check

Once all five tasks are complete:

- [ ] Run `rm -rf build && cmake -S . -B build && cmake --build build -j && ./build/cuda_template` from a clean slate.
- [ ] Verify both expected output lines appear and exit status is 0.
- [ ] Run `git log --oneline` and confirm the commit sequence:
  1. `docs: add cuda_template design spec` (from brainstorming)
  2. `feat: CMake scaffold with CUDA runtime smoke test`
  3. `feat: add CUDA_CHECK / CUDA_CHECK_LAST error helpers`
  4. `feat: add vector_add kernel and launcher`
  5. `feat: add sum_reduce kernel and full-pipeline main`
  6. `docs: add README with build, run, and starter instructions`
- [ ] Confirm no untracked files remain except `build/`.

If all three pass, the spec's success criteria are met.
