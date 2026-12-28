#!/bin/bash
# Makes gcnv-gpu/, a folder to copy to a GPU server, from the binary and libtorch in third_party/cuda.
set -e
cd "$(dirname "$0")"
SRC=third_party/cuda
rm -rf gcnv-gpu
mkdir -p gcnv-gpu/libtorch/lib gcnv-gpu/tests
cp $SRC/gcnv-torch-cuda gcnv-gpu/
cp tests/data/denoising_reference.json gcnv-gpu/tests/
cp third_party/numpy/LICENSE.txt gcnv-gpu/LICENSE.numpy.txt  # the binary includes code and tables from NumPy
# Libraries the binary links to, then those loaded only while running.
{ ldd $SRC/gcnv-torch-cuda | awk '$3 ~ /third_party\/cuda/ {print $3}'
  ls $SRC/libtorch/lib/{libnvrtc,libnvrtc-builtins,libcaffe2_nvrtc,libnvJitLink,libcublas,libcublasLt,libtorch_cuda_linalg}.so* 2>/dev/null
} | while read -r f; do cp -Lu "$f" gcnv-gpu/libtorch/lib/; done
cat > gcnv-gpu/run.sh <<'RUN'
#!/bin/bash
# ./run.sh TOOL ARGS... runs on the GPU. Set CUDA_VISIBLE_DEVICES=1 to use the second one.
# Random numbers are drawn as GATK does; GCNV_RNG=native ./run.sh ... uses the C++ generator instead.
export GCNV_DEVICE=cuda GCNV_BLOCK=${GCNV_BLOCK:-2048}
exec "$(dirname "$(readlink -f "$0")")/gcnv-torch-cuda" "$@"
RUN
cat > gcnv-gpu/check.sh <<'RUN'
#!/bin/bash
# Gradient checks against gcnvkernel: ploidy (CPU) and the three CNV modes (GPU). All four lines should end in "ok".
D=$(dirname "$(readlink -f "$0")")
"$D/run.sh" CheckPloidy && "$D/run.sh" Check "$D/tests/denoising_reference.json"
RUN
chmod +x gcnv-gpu/run.sh gcnv-gpu/check.sh
