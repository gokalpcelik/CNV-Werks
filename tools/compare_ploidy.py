#!/usr/bin/env python3
"""Compare two DetermineGermlineContigPloidy outputs: compare_ploidy.py REF/DCP NEW/DCP [prefix]"""
import sys, glob, os
import math

ref, new = sys.argv[1], sys.argv[2]
prefix = sys.argv[3] if len(sys.argv) > 3 else "CP_CNV"


def rows(path):
    with open(path) as f:
        lines = [l.rstrip("\n").split("\t") for l in f if not l.startswith("@")]
    return lines[1:]


calls = f"{ref}/{prefix}-calls"
samples = sorted(os.listdir(calls), key=lambda n: int(n.split("_")[1]))
total = differ = 0
gq, depth, mu_s, std_s = [], [], [], []
for s in samples:
    a, b = f"{calls}/{s}", f"{new}/{prefix}-calls/{s}"
    assert open(f"{a}/sample_name.txt").read() == open(f"{b}/sample_name.txt").read(), s
    for x, y in zip(rows(f"{a}/contig_ploidy.tsv"), rows(f"{b}/contig_ploidy.tsv")):
        assert x[0] == y[0]
        total += 1
        differ += x[1] != y[1]
        gq.append(abs(float(x[2]) - float(y[2])))
    x, y = rows(f"{a}/global_read_depth.tsv")[0], rows(f"{b}/global_read_depth.tsv")[0]
    depth.append(abs(float(x[0]) / float(y[0]) - 1))
    mu_s.append(abs(float(rows(f"{a}/mu_psi_s_log__.tsv")[0][0]) - float(rows(f"{b}/mu_psi_s_log__.tsv")[0][0])))
    std_s.append(float(rows(f"{a}/std_psi_s_log__.tsv")[0][0]))
print(f"samples {len(samples)}; ploidy calls {total}, different {differ}")
print(f"PLOIDY_GQ   max abs difference {max(gq):.3g}")
print(f"read depth  max relative difference {max(depth):.3g}")
print(f"mu_psi_s    max abs difference {max(mu_s):.3g} (GATK posterior sd ~{sum(std_s)/len(std_s):.2f})")
for name in ["mean_bias_j_interval__", "psi_j_log__"]:
    a = [float(r[0]) for r in rows(f"{ref}/{prefix}-model/mu_{name}.tsv")]
    b = [float(r[0]) for r in rows(f"{new}/{prefix}-model/mu_{name}.tsv")]
    sa = [float(r[0]) for r in rows(f"{ref}/{prefix}-model/std_{name}.tsv")]
    sb = [float(r[0]) for r in rows(f"{new}/{prefix}-model/std_{name}.tsv")]
    z = [abs(p - q) / s for p, q, s in zip(a, b, sa)]
    ratio = [q / p for p, q in zip(sa, sb)]
    print(f"{name}: |mu difference| / GATK sd: mean {sum(z)/len(z):.2f}, max {max(z):.2f}; sd ratio {min(ratio):.2f}-{max(ratio):.2f}")
