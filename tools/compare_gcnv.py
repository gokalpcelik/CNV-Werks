#!/usr/bin/env python3
"""Compare two GermlineCNVCaller results (gatk conda environment).

Usage: compare_gcnv.py REF_DIR NEW_DIR [--prefix CNV]
Each directory holds <prefix>-calls and, for cohort runs, <prefix>-model."""
import argparse
import os

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("ref")
parser.add_argument("new")
parser.add_argument("--prefix", default="CNV")
args = parser.parse_args()


def table(path):
    return pd.read_csv(path, sep="\t", comment="@").values


def header(path):
    with open(path) as f:
        out = []
        for line in f:
            out.append(line.rstrip("\n"))
            if not line.startswith("@"):
                return out
    return out


def directory(root, kind):
    return os.path.join(root, f"{args.prefix}-{kind}")


calls = [directory(root, "calls") for root in (args.ref, args.new)]
samples = sorted((d for d in os.listdir(calls[0]) if d.startswith("SAMPLE_")), key=lambda d: int(d[7:]))

# Same files, with the same headers.
differences = set()
listing = [sorted(os.listdir(os.path.join(c, samples[0]))) for c in calls]
if listing[0] != listing[1]:
    differences.add(f"files only in one result: {set(listing[0]) ^ set(listing[1])}")
for name in set(listing[0]) & set(listing[1]):
    a, b = (header(os.path.join(c, samples[0], name)) for c in calls)
    if name != "sample_name.txt" and a != b:
        differences.add(f"header of {name}: {a} != {b}")
for name in ["interval_list.tsv", "denoising_config.json", "calling_config.json", "gcnvkernel_version.json"]:
    if open(os.path.join(calls[0], name)).read() != open(os.path.join(calls[1], name)).read():
        differences.add(f"contents of calls/{name} differ")
print("format differences:", sorted(differences) or "none")

cells = agree = 0
events = [0, 0]
shared = 0
q_diff = []
cn_tables = []
ratio_z = []
ratio_rel = []
emission_diff = []
scalars = {"psi_s_log__": [], "read_depth_s_log__": []}
for sample in samples:
    a_dir, b_dir = (os.path.join(c, sample) for c in calls)
    assert open(os.path.join(a_dir, "sample_name.txt")).read() == open(os.path.join(b_dir, "sample_name.txt")).read()
    q = [np.exp(table(os.path.join(d, "log_q_c_tc.tsv"))) for d in (a_dir, b_dir)]
    baseline = table(os.path.join(a_dir, "baseline_copy_number_t.tsv"))[:, 0]
    assert np.array_equal(baseline, table(os.path.join(b_dir, "baseline_copy_number_t.tsv"))[:, 0])
    cn = [x.argmax(axis=1) for x in q]
    cells += len(baseline)
    agree += np.sum(cn[0] == cn[1])
    called = [c != baseline for c in cn]
    events[0] += called[0].sum()
    events[1] += called[1].sum()
    shared += np.sum(called[0] & called[1] & (cn[0] == cn[1]))
    q_diff.append(np.abs(q[0] - q[1]).max(axis=1))
    cn_tables.append((cn, baseline))
    emission = [table(os.path.join(d, "log_c_emission_tc.tsv")) for d in (a_dir, b_dir)]
    rows = np.arange(len(baseline))
    emission_diff.append(np.median(np.abs(emission[0][rows, baseline] - emission[1][rows, baseline])))
    mean = [table(os.path.join(d, "mu_denoised_copy_ratio_t.tsv"))[:, 0] for d in (a_dir, b_dir)]
    std = table(os.path.join(a_dir, "std_denoised_copy_ratio_t.tsv"))[:, 0]
    ratio_z.append(np.abs(mean[0] - mean[1]) / np.maximum(std, 1e-9))
    ratio_rel.append(np.abs(mean[0] - mean[1]) / np.maximum(mean[0], 0.1))
    for key, values in scalars.items():
        values.append([table(os.path.join(d, f"mu_{key}.tsv"))[0, 0] for d in (a_dir, b_dir)])


def runs(cn, baseline):
    """Segments of consecutive intervals with the same non-baseline copy number."""
    out = []
    start = None
    for t in range(len(cn) + 1):
        if start is not None and (t == len(cn) or cn[t] != cn[start]):
            out.append((start, t, cn[start]))
            start = None
        if start is None and t < len(cn) and cn[t] != baseline[t]:
            start = t
    return out


def matched(these, those):
    """How many segments overlap one of the same copy number in the other result, by length."""
    total = {}
    hit = {}
    for (cn_a, baseline), (cn_b, _) in zip(these, those):
        for start, end, cn in runs(cn_a, baseline):
            size = "1-2" if end - start <= 2 else "3-9" if end - start <= 9 else "10+"
            total[size] = total.get(size, 0) + 1
            hit[size] = hit.get(size, 0) + int(np.any(cn_b[start:end] == cn))
    return {k: f"{hit[k]}/{total[k]}" for k in ["1-2", "3-9", "10+"] if k in total}


q_diff = np.concatenate(q_diff)
ratio_z = np.concatenate(ratio_z)
ratio_rel = np.concatenate(ratio_rel)
print(f"samples {len(samples)}, sample x interval cells {cells}")
print(f"most probable copy number agrees: {agree}/{cells} ({100 * agree / cells:.4f}%)")
print(f"non-baseline cells: reference {events[0]}, new {events[1]}, identical in both {shared}")
ref = [(c[0], b) for c, b in cn_tables]
new = [(c[1], b) for c, b in cn_tables]
print("reference segments found in new, by intervals:", matched(ref, new))
print("new segments found in reference, by intervals:", matched(new, ref))
print(f"copy number posterior difference: mean {q_diff.mean():.2e}, 99.9th percentile {np.quantile(q_diff, 0.999):.3f}")
print(f"denoised copy ratio: median relative difference {np.median(ratio_rel):.4f}, "
      f"99th percentile {np.quantile(ratio_rel, 0.99):.4f}; in reference sd units median {np.median(ratio_z):.2f}, "
      f"99th percentile {np.quantile(ratio_z, 0.99):.2f}")
print(f"baseline log emission, median absolute difference: {np.median(emission_diff):.4f}")
for key, values in scalars.items():
    v = np.array(values)
    print(f"{key}: max difference {np.abs(v[:, 0] - v[:, 1]).max():.4f} (reference range {v[:, 0].min():.3f} to {v[:, 0].max():.3f})")

models = [directory(root, "model") for root in (args.ref, args.new)]
if all(os.path.isdir(m) for m in models):
    classes = [np.exp(table(os.path.join(m, "log_q_tau_tk.tsv"))[:, 1]) > 0.5 for m in models]
    print(f"model CNV-active intervals: reference {classes[0].sum()}, new {classes[1].sum()}, "
          f"both {np.sum(classes[0] & classes[1])}")
    for name in ["log_mean_bias_t", "psi_t_log__"]:
        a, b = (table(os.path.join(m, f"mu_{name}.tsv"))[:, 0] for m in models)
        print(f"{name}: correlation {np.corrcoef(a, b)[0, 1]:.5f}, median absolute difference {np.median(np.abs(a - b)):.4f}")
    ard = [table(os.path.join(m, "mu_ard_u_interval__.tsv"))[:, 0] for m in models]
    print("ard_u (log scale):", np.round(ard[0], 2), "vs", np.round(ard[1], 2))
    for name in sorted(os.listdir(models[0])):
        other = os.path.join(models[1], name)
        if not os.path.exists(other):
            print("missing from new model:", name)
        elif header(os.path.join(models[0], name)) != header(other):
            print("model header differs:", name, header(os.path.join(models[0], name))[:4], header(other)[:4])
