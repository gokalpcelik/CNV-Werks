# Ideas to discuss

Nothing here is planned or started.

## Other GPU backends (2026-12-28)

From general knowledge; not tested, and not checked against current releases.

| Backend | Possible? | Effort | Main obstacle |
|---|---|---|---|
| ROCm (AMD) | Yes | Small | Untested; needs an AMD GPU |
| Metal (Apple) | Not usefully | Large | No 64-bit floating point |
| OpenCL / Vulkan | In principle | Very large | libtorch has no usable support for training |

- **ROCm** is the realistic one. libtorch has ROCm builds that present the AMD GPU through the same
  interface as CUDA, so the model code should work nearly unchanged. `setup_deps.sh` and `build.sh`
  would need a `rocm` option. Speed depends on the card's 64-bit performance: strong on Instinct
  data-center cards, much weaker on consumer Radeons.
- **Metal** fails on precision. The port computes in 64-bit, which is what lets it match GATK; 32-bit
  would change results and could affect convergence. A CPU build for Apple Silicon is a separate, more
  plausible job (the build currently targets x86-64 with AVX2).
- **OpenCL / Vulkan** would mean giving up libtorch for the GPU part: hand-written kernels and
  gradients, all checked against GATK. 64-bit support is optional in both and varies by device.

## AMD Polaris cards (RX 470-590, RX 640; 2026-12-28)

One web search for the RX 580; nothing tried. Versions are as the community projects describe them.

- AMD no longer supports Polaris (gfx803) in current ROCm releases, so the official libtorch ROCm
  download is not something to count on.
- Community builds: [spy1134/rocm-gfx803](https://github.com/spy1134/rocm-gfx803) (ROCm 6.4.4,
  PyTorch 2.8) and [woodrex83/ROCm-For-RX580](https://github.com/woodrex83/ROCm-For-RX580) (ROCm 6.1.2,
  PyTorch 2.4.0 Docker images). [AMD forum proposal](https://devcommunity.amd.com/t/proposal-call-for-contributors-community-qualification-of-gfx803-polaris-rx-570-580-in-therock/881)
  to qualify these cards again.
- Nothing found about libtorch itself. A from-source PyTorch build also produces the C++ libraries, but
  older than the 2.16 used now.
- One project reports fixing wrong-result bugs on gfx803: run the gradient checks and a slice comparison
  before trusting any calls.
- RX 580: about 0.39 TFLOPS 64-bit on paper (4060 Ti: 0.34), from remembered specs. 8 GB is tight for
  block 0 (about 6.2 GB on the full data); 4 GB needs smaller blocks.

### RX 640 with 2 GB, 2048 intervals per block

Estimate for the full data, not a measurement:

| Item | Approx. |
|---|---|
| Data kept on the GPU (all intervals; does not shrink with smaller blocks) | 0.63 GB |
| Parameters and optimizer state | 0.08 GB |
| One block being computed (224 MB observed earlier) | 0.22 GB |
| Driver and library overhead | 0.3 GB or more |
| Total | about 1.3 GB, possibly more |

- Might fit if the card is not driving a display; otherwise add an option not to keep the data on the GPU.
- About 0.08 TFLOPS 64-bit (remembered specs), so probably slower than the CPU build on a Ryzen 7 5700X.
  Use the CPU build on such a machine.
- To do when the GPU is free: measure peak memory at block 2048 on the 4060 Ti.
