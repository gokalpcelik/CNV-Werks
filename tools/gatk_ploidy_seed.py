#!/usr/bin/env python3
"""Rerun GATK's cohort ploidy Python step with another random seed, to measure GATK's own
run-to-run variation. Run in the gatk conda environment.

Usage: GATK_LOCAL_JAR=... gatk_ploidy_seed.py GATK_LOG COUNTS_DIR MODEL_INTERVALS OUT_DIR SEED"""
import glob, os, re, subprocess, sys, zipfile
import h5py
import numpy as np

log, counts_dir, intervals, out, seed = sys.argv[1:6]
os.makedirs(out, exist_ok=True)
wanted = [tuple(l.rstrip("\n").split("\t")) for l in open(intervals) if not l.startswith("@")][1:]
contigs = list(dict.fromkeys(w[0] for w in wanted))
keys = {(c, int(s), int(e)) for c, s, e in wanted}

metadata = os.path.join(out, "coverage.tsv")
with open(metadata, "w") as f:
    for i, path in enumerate(sorted(glob.glob(os.path.join(counts_dir, "*.hdf5")))):
        with h5py.File(path, "r") as h:
            names = [x.decode() for x in h["intervals/indexed_contig_names"][()]]
            table = h["intervals/transposed_index_start_end"][()]
            values = h["counts/values"][()][0]
            sample = h["sample_metadata/sample_name"][()][0].decode()
            if i == 0:
                for line in h["locatable_metadata/sequence_dictionary"][()][0].decode().splitlines():
                    f.write(line + "\n")
                f.write("SAMPLE_NAME\t" + "\t".join(contigs) + "\n")
        total = dict.fromkeys(contigs, 0)
        for c, s, e, v in zip(table[0].astype(int), table[1].astype(int), table[2].astype(int), values):
            if (names[c], s, e) in keys:
                total[names[c]] += int(v)
        f.write(sample + "\t" + "\t".join(str(total[c]) for c in contigs) + "\n")

# The arguments GATK passed, as recorded in its DEBUG log.
args = [m.group(1) for m in re.finditer(r"ScriptExecutor -\s+(--\S+)", open(log).read())]
replace = {"--sample_coverage_metadata": metadata, "--interval_list": intervals,
           "--output_calls_path": os.path.join(out, "CP_CNV-calls"),
           "--output_model_path": os.path.join(out, "CP_CNV-model")}
args = [f"{a.split('=')[0]}={replace[a.split('=')[0]]}" if a.split("=")[0] in replace else a for a in args]

jar = os.environ["GATK_LOCAL_JAR"]  # the gatk-package-*-local.jar
with zipfile.ZipFile(jar) as z:
    name = next(n for n in z.namelist() if n.endswith("/cohort_determine_ploidy_and_depth.py"))
    script = os.path.join(out, "cohort_determine_ploidy_and_depth.py")
    open(script, "wb").write(z.read(name))
subprocess.run([sys.executable, script, *args, f"--random_seed={seed}"], check=True)
