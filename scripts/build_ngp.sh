#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ngp_source="${NGP_SOURCE:-$project_dir/.cache/instant-ngp}"
ngp_build="${NGP_BUILD_DIR:-$project_dir/.cache/ngp-build}"
ngp_revision=abe236ee00cf90cfca6e36e65c00435d5b21f50a
python_exec="${NGP_PYTHON:-$project_dir/.venv/bin/python}"

if [[ ! -d "$ngp_source/.git" ]]; then
  mkdir -p "$ngp_source"
  git -C "$ngp_source" init
  git -C "$ngp_source" remote add origin https://github.com/NVlabs/instant-ngp.git
  git -C "$ngp_source" fetch --depth 1 origin "$ngp_revision"
  git -C "$ngp_source" checkout --detach FETCH_HEAD
  git -C "$ngp_source" submodule update --init --recursive --depth 1
fi

# Work around template errors in the pinned CUTLASS and pybind11 when
# compiling this Instant-NGP revision with CUDA 13.2 and GCC 15.
if [[ "$(git -C "$ngp_source" rev-parse HEAD)" == "$ngp_revision" ]]; then
  sed -i 's/\.set_slice3x3(/.set_slice_3x3(/g' \
    "$ngp_source/dependencies/tiny-cuda-nn/dependencies/cutlass/include/cutlass/matrix.h"
  sed -i 's/struct factory<Func, void_type (\*)(), Return(Args\.\.\.)> {/struct factory<Func, void_type (*)(), Return(Args...), void_type()> {/' \
    "$ngp_source/dependencies/pybind11/include/pybind11/detail/init.h"
fi

cuda_compiler="$(command -v nvcc)"
cuda_home="${CUDA_HOME:-$(cd "$(dirname "$cuda_compiler")/.." && pwd)}"
if [[ -z "${TCNN_CUDA_ARCHITECTURES:-}" ]]; then
  # Detect the compute capability of the first GPU, e.g. 8.9 -> 89.
  detected="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' .' || true)"
  TCNN_CUDA_ARCHITECTURES="${detected:-89}"
fi
export TCNN_CUDA_ARCHITECTURES
echo "Building for CUDA architecture $TCNN_CUDA_ARCHITECTURES"
cmake -S "$ngp_source" -B "$ngp_build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$cuda_compiler" \
  -DCUDAToolkit_ROOT="$cuda_home" -DCMAKE_CUDA_ARCHITECTURES="$TCNN_CUDA_ARCHITECTURES" \
  -DNGP_BUILD_WITH_GUI=OFF -DNGP_BUILD_WITH_OPTIX=OFF -DNGP_BUILD_WITH_VULKAN=OFF \
  -DNGP_BUILD_WITH_RTC=ON -DNGP_BUILD_EXECUTABLE=OFF -DPython_EXECUTABLE="$python_exec"
cmake --build "$ngp_build" --parallel "${NGP_BUILD_JOBS:-5}"
