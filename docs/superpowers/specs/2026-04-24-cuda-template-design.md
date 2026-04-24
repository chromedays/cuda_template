# cuda_template — Design

**Date:** 2026-04-24
**Status:** Approved design (pre-implementation)

## Purpose

A minimal, reusable CUDA C++ starter project that a developer can clone to begin a new CUDA project without writing build plumbing from scratch. The template is opinionated about *structure* (header-declares-launcher / source-defines-kernel) but deliberately lean on *features* — no tests, no tooling configs, no containers.

## Scope

### In scope

- Linux-only, CMake-based build
- Two sample kernels: `vector_add` and a two-pass sum `reduction`
- A small CUDA error-check helper (`CUDA_CHECK`, `CUDA_CHECK_LAST`) that aborts on failure
- A short README covering requirements, build/run, and how to repurpose the template
- `CMAKE_CUDA_ARCHITECTURES=native` by default, overridable from the command line

### Non-goals

- No tests (no GoogleTest), no formatter/linter configs (no clang-format, no clang-tidy)
- No benchmark harness
- No `.gitignore`, Dockerfile, devcontainer, or `.vscode/` configs
- No Windows or macOS support
- No Python bindings, no install/export rules, no `find_package` consumability
- No RAII device-memory wrapper — raw `cudaMalloc` / `cudaFree` in `main.cu`

## Project Layout

```
cuda_template/
  CMakeLists.txt
  README.md
  include/cuda_template/
    cuda_check.cuh
    vector_add.cuh
    reduction.cuh
  src/
    main.cu
    vector_add.cu
    reduction.cu
```

Rationale: public kernel launchers are declared in `.cuh` headers under a namespaced include directory; implementations (both `__global__` kernels and their host-side launch wrappers) live in `src/`. `main.cu` consumes the library via `#include <cuda_template/vector_add.cuh>` — the same pattern real CUDA projects adopt once they grow past a single file, so a clone doesn't need restructuring on day 2.

## Build System

- **Tooling:** CMake ≥ 3.20. `CMAKE_CUDA_ARCHITECTURES=native` auto-detection requires CMake ≥ 3.24; on 3.20–3.23 the user must pass `-DCMAKE_CUDA_ARCHITECTURES=<sm>` explicitly (the CMakeLists emits a `FATAL_ERROR` in that case if no value is set).
- **Project declaration:** `project(cuda_template LANGUAGES CXX CUDA)`.
- **Standards:** `CMAKE_CXX_STANDARD=17`, `CMAKE_CUDA_STANDARD=17`, both with `STANDARD_REQUIRED=ON` and `EXTENSIONS=OFF`.
- **Architectures:** default to `native`, but skip the assignment if the user already passed `-DCMAKE_CUDA_ARCHITECTURES=...`:
  ```cmake
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  ```
  This must appear before the `project(...)` call so CMake picks it up during CUDA toolchain detection.
- **Target:** one executable `cuda_template`, sources `src/main.cu src/vector_add.cu src/reduction.cu`, with `target_include_directories(cuda_template PUBLIC include)`.
- **Dependencies:** none (only CUDA Runtime, which comes with the toolkit).
- **No subdirectories, no install rules, no export sets.**

**Build and run:**
```
cmake -S . -B build
cmake --build build -j
./build/cuda_template
```

## Kernel API Convention

Headers (`include/cuda_template/<name>.cuh`) declare a host-callable **launcher** function inside `namespace cuda_template`. The `__global__` kernel itself is an implementation detail of the corresponding `.cu` file and is not exposed. This keeps callers free of launch-syntax (`<<<...>>>`) and means downstream code doesn't need CUDA-specific preprocessor context to include the header.

### `vector_add.cuh`

```cpp
#pragma once
#include <cuda_runtime.h>

namespace cuda_template {
// c[i] = a[i] + b[i] for i in [0, n). All pointers are device memory.
void launch_vector_add(const float* a, const float* b, float* c, int n,
                       cudaStream_t stream = 0);
}
```

`vector_add.cu` defines:
- `__global__ void vector_add_kernel(const float*, const float*, float*, int)` — standard `idx = blockIdx.x * blockDim.x + threadIdx.x` with an `if (idx < n)` bounds check.
- `launch_vector_add(...)` — chooses `block_size = 256`, computes `grid = (n + block_size - 1) / block_size`, launches the kernel on the given stream, then calls `CUDA_CHECK_LAST()`.

### `reduction.cuh`

```cpp
#pragma once
#include <cuda_runtime.h>

namespace cuda_template {
// Reduces n floats to a single sum written to d_out[0].
// Internally performs a two-pass block reduction over a small scratch buffer.
void launch_sum_reduce(const float* d_in, float* d_out, int n,
                       cudaStream_t stream = 0);
}
```

`reduction.cu` implements a textbook two-pass block reduction:
1. First pass: each block reduces `block_size` inputs into one partial sum in a scratch buffer, using shared memory with sequential addressing (no bank conflicts).
2. Second pass: a single block reduces the partials into `d_out[0]`.

The launcher allocates the scratch buffer internally via stream-ordered `cudaMallocAsync` / `cudaFreeAsync` (updated from the original `cudaMalloc` / `cudaFree` during implementation so the allocation obeys the caller's stream). Readability is prioritized over cleverness — no warp-shuffle or cooperative-groups tricks.

## Error Handling

`include/cuda_template/cuda_check.cuh`:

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

**Rules of use:**
- Every `cudaMalloc`, `cudaMemcpy`, `cudaFree`, `cudaStreamCreate/Destroy` call in `main.cu` and in launcher bodies is wrapped with `CUDA_CHECK(...)`.
- Every kernel launch (`kernel<<<grid, block, shmem, stream>>>(...)`) is immediately followed by `CUDA_CHECK_LAST()` inside the launcher.

**Abort semantics:** `std::abort()` (not `exit(1)`) so a debugger breaks at the faulting site and a core dump is produced. This is deliberate: templates should surface problems loudly; real applications that clone this will want recoverable error paths and should replace the macro's body as a first step.

## `main.cu`

- Sets `n = 1 << 20` (roughly 1M floats).
- Allocates three device buffers for `vector_add` (`a`, `b`, `c`) via `cudaMalloc`, fills `a` and `b` from host buffers via `cudaMemcpy` (e.g. `a[i] = 1.0f`, `b[i] = 2.0f`).
- Calls `cuda_template::launch_vector_add(a, b, c, n)`.
- Allocates a device scalar `d_sum`, calls `cuda_template::launch_sum_reduce(c, d_sum, n)`.
- `cudaMemcpy`s `d_sum` back to host, prints the result (expected `3.0f * n`).
- Frees all device allocations.
- Every CUDA runtime call is wrapped in `CUDA_CHECK`.

No RAII, no smart pointers, no custom allocators — raw pointers and manual cleanup, because the value of the template is showing the bare CUDA flow.

## README

Three short sections:

1. **Requirements** — Linux, CUDA Toolkit ≥ 12.0, CMake ≥ 3.20 (≥ 3.24 for `native` auto-detection), a C++17 host compiler, and an NVIDIA GPU visible to `nvidia-smi`.
2. **Build & run** — the two-command recipe, plus one line on overriding architectures: `cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=86`.
3. **Using this as a starter** — two bullets:
   - Rename `project(cuda_template ...)` in `CMakeLists.txt` and rename the `cuda_template` namespace and `include/cuda_template/` directory to match the new project.
   - Replace the sample kernels in `src/` and `include/cuda_template/` with the real ones.

No badges, no "Features," no contribution guide.

## Success Criteria

A user who clones the template on a Linux machine with a supported NVIDIA GPU and CUDA Toolkit installed can:
1. Run `cmake -S . -B build && cmake --build build -j` and get a successful build.
2. Run `./build/cuda_template` and see a printed sum equal to `3.0f * (1 << 20)` (within float tolerance).
3. Rename the project in under five minutes by following the README's "Using this as a starter" section.
