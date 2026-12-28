# Notes

## IMPORTANT, open: PAR handling (to be planned)

Noted 2026-12-27. No plan or code change yet.

**Problem.** PAR1 and PAR2 have two copies in both sexes, but the expected (baseline) copy number on chrX
comes from the contig ploidy, so it is 1 in samples with one X. Calls and copy ratios there are unreliable,
and a ratio near 2 can be reported as a duplication in males.

**Reference used (stated by the user):** PAR is masked on chrY, so all PAR reads map to chrX. The correct copy
number on chrX in PAR is therefore 2 in every sample, male or female. A baseline of 1 is wrong for this data,
and chrY PAR should have no reads.

hg38 coordinates:

| Region | chrX | chrY |
|---|---|---|
| PAR1 | 10,001 - 2,781,479 | 10,001 - 2,781,479 |
| PAR2 | 155,701,383 - 156,030,895 | 56,887,903 - 57,217,415 |

**Evidence: chrX:1465329-1466708 (PAR1), slice run, 48 samples, median denoised copy ratio.**

| Tool | 25 samples with baseline 1 | 23 samples with baseline 2 |
|---|---|---|
| GATK 4.7.0.0 | 1.04 | 1.91 |
| C++ | 1.96 | 1.98 |

- Mappability (1.00) and GC (65%) do not explain the difference.
- It is not a fixed difference between the tools: in earlier runs, PAR1 intervals changed state with the random seed.
- GATK and C++ copy numbers differed at this interval in 4 of the 5 samples compared.

Later the same day: a GATK slice run with seed 7 gave the same state as seed 1984 (1.01 / 1.93), while in the
full-data runs the two tools were the other way round at this interval (mean copy number where they differed:
GATK 2.0, C++ 1.0). So either tool can land in either state.

C++ slice with seed 7 (GPU) then gave 1.02 / 1.90, the same state GATK showed, against 1.96 / 1.98 with seed
1984. This confirms the state depends on the random seed, not on the tool.

**Until handled:** do not trust calls in PAR from either tool. Options to weigh in the plan: exclude PAR from
the interval list, or give PAR on chrX a baseline of 2 (separately or within the run).
