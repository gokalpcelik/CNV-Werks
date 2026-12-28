#!/bin/bash
# ./build.sh        builds gcnv-torch (CPU) against the libtorch and static HDF5 and htslib in third_party/ (see setup_deps.sh).
# ./build.sh cuda   builds third_party/cuda/gcnv-torch-cuda against the CUDA libtorch in third_party/cuda/libtorch.
# The binaries find libtorch relative to themselves, so the folder can be moved as a whole.
set -e
cd "$(dirname "$0")"
HDF5=third_party/hdf5
HDF5_LIB=$(dirname "$(find "$HDF5" -name libhdf5.a | head -1)")
case "${1:-cpu}" in
    cpu)  TORCH=third_party/libtorch; OUT=gcnv-torch; RPATH='$ORIGIN/third_party/libtorch/lib'
          LIBS=(-ltorch -ltorch_cpu -lc10) ;;
    cuda) TORCH=third_party/cuda/libtorch; OUT=third_party/cuda/gcnv-torch-cuda; RPATH='$ORIGIN/libtorch/lib'
          LIBS=(-Wl,--no-as-needed -ltorch -ltorch_cuda -ltorch_cpu -lc10_cuda -lc10 -Wl,--as-needed) ;;
    *)    echo "usage: $0 [cpu|cuda]" >&2; exit 2 ;;
esac
HTSLIB=third_party/htslib
g++ -std=c++20 -O3 -march=x86-64-v3 -pthread main.cpp -o "$OUT" \
    -isystem "$TORCH/include" -isystem "$TORCH/include/torch/csrc/api/include" -isystem "$HDF5/include" -isystem "$HTSLIB/include" \
    -L"$TORCH/lib" "${LIBS[@]}" "$HDF5_LIB/libhdf5.a" "$HTSLIB/lib/libhts.a" -lz -ldl -lm \
    -Wl,-rpath,"$RPATH" -Wl,--disable-new-dtags
