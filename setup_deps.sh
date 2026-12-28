#!/bin/bash
# ./setup_deps.sh        fetches the CPU libtorch into third_party/libtorch (for ./build.sh).
# ./setup_deps.sh cuda   fetches the CUDA libtorch into third_party/cuda/libtorch (for ./build.sh cuda). About 2 GB.
# Either way NumPy's ziggurat tables are fetched and static HDF5 and htslib are built, all under third_party/.
# Needs curl, unzip, bzip2, cmake, make, gcc, g++ and zlib headers.
set -e
cd "$(dirname "$0")"
MODE=${1:-cpu}
[[ $MODE == cpu || $MODE == cuda ]] || { echo "usage: $0 [cpu|cuda]" >&2; exit 2; }
TORCH_VERSION=2.16.0
HDF5_VERSION=2.3.1
HDF5_SHA256=83775fe2e37f50d49ad4b18a60a86158fe2641b2473cb209206f8da042aa86bc
TORCH_SHA256=3e8be57d320902cf3d6811df6771c02e16884318933e9e977809e743b0d90c33
CUDA_TAG=cu132
CUDA_TORCH_SHA256=dc7e73284f71791fa61eacce779721121f968baa2f65daecf3ef6c90cf207c48
NVRTC_URL=https://files.pythonhosted.org/packages/1e/39/c58835ec8392a91b8d7bad83760eafc3085f64788b722ec2b44a27b3ca3e/nvidia_cuda_nvrtc-13.2.86-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl
NVRTC_SHA256=8111c5130e967b78222ea2124145f8efe9ce201b752b2579a2513100a53be1c5
HTSLIB_VERSION=1.25
HTSLIB_SHA256=158c271e4e2986bb2dd11283b640edc10c56695b293df77a109ce99480303730
# NumPy is not built: numpy_rng.hpp needs only its table of constants, to draw the same normals as GATK's NumPy.
NUMPY_VERSION=1.26.2
NUMPY_SHA256=f65738447676ab5777f11e6bbbdb8ce11b785e105f690bc45966574816b6d3ea
mkdir -p third_party/downloads third_party/src
cd third_party
[ -f downloads/hdf5-$HDF5_VERSION.tar.gz ] || curl -sSfL -o downloads/hdf5-$HDF5_VERSION.tar.gz \
    "https://github.com/HDFGroup/hdf5/releases/download/$HDF5_VERSION/hdf5-$HDF5_VERSION.tar.gz"
printf '%s  %s\n' $HDF5_SHA256 downloads/hdf5-$HDF5_VERSION.tar.gz | sha256sum -c

if [[ $MODE == cpu ]]; then
    [ -f downloads/libtorch.zip ] || curl -sSfL -o downloads/libtorch.zip \
        "https://download.pytorch.org/libtorch/cpu/libtorch-shared-with-deps-$TORCH_VERSION%2Bcpu.zip"
    printf '%s  %s\n' $TORCH_SHA256 downloads/libtorch.zip | sha256sum -c
    rm -rf libtorch
    unzip -q downloads/libtorch.zip
else
    ZIP=downloads/libtorch-$TORCH_VERSION-$CUDA_TAG.zip
    [ -f $ZIP ] || curl -sSfL -o $ZIP \
        "https://download.pytorch.org/libtorch/$CUDA_TAG/libtorch-shared-with-deps-$TORCH_VERSION%2B$CUDA_TAG.zip"
    [ -f downloads/nvrtc.whl ] || curl -sSfL -o downloads/nvrtc.whl "$NVRTC_URL"
    printf '%s  %s\n' $CUDA_TORCH_SHA256 $ZIP $NVRTC_SHA256 downloads/nvrtc.whl | sha256sum -c
    rm -rf cuda/libtorch && mkdir -p cuda
    unzip -q $ZIP -d cuda
    # NVIDIA's runtime compiler needs its builtins, which libtorch does not ship
    unzip -q -o -j downloads/nvrtc.whl '*/libnvrtc-builtins.so*' -d cuda/libtorch/lib
fi

rm -rf hdf5 src/build src/hdf5-$HDF5_VERSION
tar -xzf downloads/hdf5-$HDF5_VERSION.tar.gz -C src
cmake -S src/hdf5-$HDF5_VERSION -B src/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PWD/hdf5" \
    -DBUILD_SHARED_LIBS=OFF -DBUILD_STATIC_LIBS=ON -DBUILD_TESTING=OFF -DHDF5_BUILD_TOOLS=OFF -DHDF5_BUILD_EXAMPLES=OFF \
    -DHDF5_BUILD_HL_LIB=OFF -DHDF5_BUILD_CPP_LIB=OFF -DHDF5_ENABLE_ZLIB_SUPPORT=ON -DHDF5_ENABLE_SZIP_SUPPORT=OFF
cmake --build src/build -j4
cmake --install src/build

# htslib writes the VCFs; only local files are needed, so the optional codecs and network support are off.
[ -f downloads/htslib-$HTSLIB_VERSION.tar.bz2 ] || curl -sSfL -o downloads/htslib-$HTSLIB_VERSION.tar.bz2 \
    "https://github.com/samtools/htslib/releases/download/$HTSLIB_VERSION/htslib-$HTSLIB_VERSION.tar.bz2"
printf '%s  %s\n' $HTSLIB_SHA256 downloads/htslib-$HTSLIB_VERSION.tar.bz2 | sha256sum -c
rm -rf htslib src/htslib-$HTSLIB_VERSION
tar -xjf downloads/htslib-$HTSLIB_VERSION.tar.bz2 -C src
(cd src/htslib-$HTSLIB_VERSION && ./configure --prefix="$PWD/../../htslib" --disable-bz2 --disable-lzma --disable-libcurl \
    --disable-gcs --disable-s3 --without-libdeflate && make -j4 && make install)

[ -f downloads/numpy-$NUMPY_VERSION.tar.gz ] || curl -sSfL -o downloads/numpy-$NUMPY_VERSION.tar.gz \
    "https://files.pythonhosted.org/packages/source/n/numpy/numpy-$NUMPY_VERSION.tar.gz"
printf '%s  %s\n' $NUMPY_SHA256 downloads/numpy-$NUMPY_VERSION.tar.gz | sha256sum -c
rm -rf numpy && mkdir numpy
tar -xzf downloads/numpy-$NUMPY_VERSION.tar.gz -C numpy --transform='s|.*/||' \
    numpy-$NUMPY_VERSION/numpy/random/src/distributions/ziggurat_constants.h numpy-$NUMPY_VERSION/LICENSE.txt
