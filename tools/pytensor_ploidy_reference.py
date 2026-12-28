#!/usr/bin/env python3
"""Evaluate gcnvkernel's ploidy model at fixed points (run inside the gatk conda environment).
Writes the reference values used by the C++ check `CheckPloidy`."""
import numpy as np
import pymc as pm
import gcnvkernel as g
from gcnvkernel.structs.metadata import SampleCoverageMetadata
from gcnvkernel.models.model_ploidy import PloidyModel, PloidyWorkspace

contigs = ["1", "X", "Y"]
t_j = [200, 100, 20]
counts = [[20000, 5200, 40], [18000, 9100, 0]]
priors = {"1": np.array([0.0001, 0.0001, 0.9997, 0.0001]),
          "X": np.array([0.0, 0.99, 0.01, 0.0]),
          "Y": np.array([0.5, 0.4999, 0.0001, 0.0])}
config = g.PloidyModelConfig(contig_ploidy_prior_map=priors, mean_bias_sd=0.01, psi_j_scale=0.001,
                             psi_s_scale=0.0001, mapping_error_rate=0.01)
intervals = [g.Interval(c, i + 1, i + 1) for c, t in zip(contigs, t_j) for i in range(t)]
metadata = g.IntervalListMetadata(intervals)
collection = g.SampleMetadataCollection()
names = ["a", "b"]
for name, row in zip(names, counts):
    collection.add_sample_coverage_metadata(SampleCoverageMetadata(name, np.array(row), contigs))
workspace = PloidyWorkspace(config, metadata, names, collection)
model = PloidyModel(config, workspace)
values = model.value_vars
logp = model.compile_logp()
dlogp = model.compile_dlogp()
emission = model.compile_fn(model.replace_rvs_by_values([model["logp_sjk"]])[0], inputs=values,
                            on_unused_input="ignore")
theta = {"mean_bias_j_interval__": np.array([0.01, -0.02, 0.005]),
         "psi_j_log__": np.array([-6.0, -7.0, -5.5]),
         "psi_s_log__": np.array([-8.0, -9.0])}
order = ["mean_bias_j_interval__", "psi_j_log__", "psi_s_log__"]
print("variables", [v.name for v in values])
print("logp", repr(float(logp(theta))))
grads = dict(zip([v.name for v in values], np.split(dlogp(theta), np.cumsum([theta[v.name].size for v in values])[:-1])))
print("grad", [repr(float(x)) for n in order for x in grads[n]])
print("emission", [repr(float(x)) for x in emission(theta).ravel()])
