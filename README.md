# cuda_template

A minimal CUDA C++ starter: CMake build, a couple of sample kernels, and a tiny error-check helper. Linux only.

## Requirements

- Linux
- CUDA Toolkit ≥ 12.0
- CMake ≥ 3.20. On 3.24+ the default arch is `native` (auto-detected from the build machine's GPU); on 3.20–3.23 the default is `sm_80` (Ampere). Either way you can override with `-DCMAKE_CUDA_ARCHITECTURES=<sm>`.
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

1. Rename `project(cuda_template ...)` and `add_executable(cuda_template ...)` in `CMakeLists.txt`. Rename the `cuda_template` namespace and the `include/cuda_template/` directory to match.
2. Replace the sample kernels in `src/` and `include/cuda_template/` with your own. Keep the header-declares-launcher / source-defines-kernel split.
