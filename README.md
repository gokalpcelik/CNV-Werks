# gcnv-torch

GATK 4.7.0.0 germline CNV calling in C++, with gradients from libtorch, on the CPU or an NVIDIA GPU.

One binary provides four tools:

| Tool | Modes | Runs on |
|---|---|---|
| `FilterIntervals` | | CPU |
| `DetermineGermlineContigPloidy` | cohort and case | CPU |
| `GermlineCNVCaller` | cohort and case | CPU, or training steps on a GPU |
| `PostprocessGermlineCNVCalls` | | CPU |

Arguments, argument files and output layouts follow GATK. No Java, Python or conda is needed to run it. By default it
draws the same random numbers as GATK (seed 1984, NumPy's PCG64 and ziggurat).

## Requirements

- Linux x86-64 with AVX2 (`x86-64-v3`)
- g++ with C++20, cmake, make, curl, unzip, bzip2 and the zlib headers:

      sudo apt install g++ make cmake curl unzip bzip2 zlib1g-dev      # Debian, Ubuntu
      sudo dnf install gcc-c++ make cmake curl unzip bzip2 zlib-devel  # Fedora

- GPU build only: an NVIDIA driver for CUDA 13 (580 or newer). No CUDA toolkit or CUDA compiler is needed.

## Install

    git clone git@github.com:gokalpcelik/CNV-Werks.git
    cd CNV-Werks

`setup_deps.sh` downloads libtorch 2.16.0, HDF5 2.3.1, htslib 1.25 and NumPy 1.26.2 (only its table of constants) into
`third_party/`, checks their SHA-256 sums and builds HDF5 and htslib statically.

### CPU

    ./setup_deps.sh
    ./build.sh                # builds ./gcnv-torch
    ./gcnv-torch --help

### GPU

    ./setup_deps.sh cuda      # about 2 GB of downloads
    ./build.sh cuda           # builds third_party/cuda/gcnv-torch-cuda

Check the gradients on the machine with the GPU; all four lines must end in `ok`:

    B=third_party/cuda/gcnv-torch-cuda
    $B CheckPloidy && GCNV_DEVICE=cuda $B Check tests/data/denoising_reference.json

On a Slurm cluster, run the check through `srun --gres=gpu:1`.

### Moving a build to another machine

- Build on the same or an older Linux release than the machines that run it.
- The binary finds libtorch relative to its own location, so move the whole folder rather than the binary alone.
- For a GPU build, `./package_gpu.sh` collects the binary and the libraries it needs into `gcnv-gpu/`. There,
  `./check.sh` runs the checks and `./run.sh TOOL ARGS...` runs a tool on the GPU.

## Run

`TOOL --help` lists every option. The CPU binary is `./gcnv-torch`. For the GPU, use
`third_party/cuda/gcnv-torch-cuda` with `--device cuda` (or `GCNV_DEVICE=cuda`).

A cohort run, with `-I` given once per sample:

    G=./gcnv-torch
    INPUTS=(); for f in *.hdf5; do INPUTS+=(-I "$f"); done

    $G FilterIntervals -L intervals.interval_list --annotated-intervals annotated.tsv \
        -imr OVERLAPPING_ONLY -O filtered.interval_list "${INPUTS[@]}"

    $G DetermineGermlineContigPloidy -L filtered.interval_list -imr OVERLAPPING_ONLY \
        --contig-ploidy-priors contig_priors.tsv --output DCP --output-prefix CP_CNV "${INPUTS[@]}"

    $G GermlineCNVCaller --run-mode COHORT -L filtered.interval_list -imr OVERLAPPING_ONLY \
        --contig-ploidy-calls DCP/CP_CNV-calls --annotated-intervals annotated.tsv \
        --output GCNV --output-prefix CNV "${INPUTS[@]}"

    $G PostprocessGermlineCNVCalls --calls-shard-path GCNV/CNV-calls --model-shard-path GCNV/CNV-model \
        --contig-ploidy-calls DCP/CP_CNV-calls --allosomal-contig chrX --allosomal-contig chrY --sample-index 0 \
        --output-genotyped-intervals sample0_interval.vcf.gz --output-genotyped-segments sample0_segments.vcf.gz \
        --output-denoised-copy-ratios sample0_ratios.tsv

### Case mode

Case mode applies the models of an earlier cohort run to new samples; one sample is enough. The intervals and priors
come from the models, so `-L`, `--contig-ploidy-priors` and `--annotated-intervals` are not given.

    G=./gcnv-torch

    $G DetermineGermlineContigPloidy --model DCP/CP_CNV-model \
        --output DCP_case --output-prefix CP_CASE -I new_sample.hdf5

    $G GermlineCNVCaller --run-mode CASE --model GCNV/CNV-model --contig-ploidy-calls DCP_case/CP_CASE-calls \
        --output GCNV_case --output-prefix CASE -I new_sample.hdf5

    $G PostprocessGermlineCNVCalls --calls-shard-path GCNV_case/CASE-calls --model-shard-path GCNV/CNV-model \
        --contig-ploidy-calls DCP_case/CP_CASE-calls --allosomal-contig chrX --allosomal-contig chrY --sample-index 0 \
        --output-genotyped-intervals new_sample_interval.vcf.gz --output-genotyped-segments new_sample_segments.vcf.gz \
        --output-denoised-copy-ratios new_sample_ratios.tsv

Case mode has not yet been compared with GATK.

### Settings

| Setting | Meaning | Default |
|---|---|---|
| `--threads` | CPU threads | 8 |
| `--device`, `GCNV_DEVICE` | `cpu` or `cuda` | `cpu` |
| `--block-size`, `GCNV_BLOCK` | Intervals per gradient block; smaller uses less working memory, 0 is all at once | 0 (2048 in `gcnv-gpu/run.sh`) |
| `GCNV_RNG` | `numpy` (as GATK) or `native` | `numpy` |

When training on a GPU, the data, parameters and optimizer state stay in GPU memory, whatever the block size.

## Agreement with GATK

One cohort of 48 samples and 204,366 intervals (9.8 million interval calls), seed 1984:

| Compared | Interval calls differing |
|---|---|
| GATK on one machine against GATK on another | 88 |
| This port on a GPU (block size 0) against GATK | 30 |

Results on other data may differ.

## Differences from GATK

- The segments VCF has one more tag, `QSEC`, a corrected `QSE`.
- There is no annotation step.
- `--tmp-dir`, `--verbosity` and `-imr` are accepted and ignored.
- Pseudoautosomal regions are not handled specially: see [NOTES.md](NOTES.md).

## Repository

| Path | Content |
|---|---|
| `main.cpp`, `*.hpp` | Sources; `help.hpp` lists every option |
| `tests/data/` | Synthetic reference for the gradient check, produced by `gcnvkernel` |
| `tools/` | Scripts that compare results with GATK; they run in GATK's conda environment |

The NumPy tables fetched by `setup_deps.sh` are under NumPy's BSD license, which `package_gpu.sh` ships with the binary.
