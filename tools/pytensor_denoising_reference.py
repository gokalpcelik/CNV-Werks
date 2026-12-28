#!/usr/bin/env python3
"""Evaluate gcnvkernel's denoising model and caller on a toy problem (gatk conda environment).

Usage: pytensor_denoising_reference.py OUTPUT.json
The output is what the C++ check `Check` reads."""
import json
import sys

import numpy as np
import pytensor
import gcnvkernel as g
from gcnvkernel.models.model_denoising_calling import DenoisingModel
from gcnvkernel.tasks.task_cohort_denoising_calling import HHMMClassAndCopyNumberCaller
from gcnvkernel.structs.interval import GCContentAnnotation
from gcnvkernel.structs.metadata import SamplePloidyMetadata, SampleReadDepthMetadata

S, T, D, G, C = 3, 40, 2, 4, 4
rng = np.random.RandomState(7)

intervals = []
for t in range(T):
    contig, k = ("1", t) if t < 28 else ("X", t - 28)
    start = 1000 + 700 * k + (20000 if t >= 15 and contig == "1" else 0)
    interval = g.Interval(contig, start, start + 300)
    interval.add_annotation("GC_CONTENT", GCContentAnnotation(float(np.round(rng.uniform(0.2, 0.8), 6))))
    intervals.append(interval)
ploidy = [[2, 2], [2, 1], [1, 2]]  # per sample: contig 1, contig X
depth = [80.0, 120.0, 55.0]
average = [2.0, 1.7, 1.3]
counts = np.zeros((S, T), dtype=np.uint32)
for s in range(S):
    for t in range(T):
        cn = ploidy[s][0 if t < 28 else 1]
        if s == 0 and 8 <= t < 13:
            cn = 1
        counts[s, t] = rng.poisson(depth[s] * cn * rng.uniform(0.8, 1.2))
names = ["a", "b", "c"]
collection = g.SampleMetadataCollection()
for s, name in enumerate(names):
    collection.add_sample_ploidy_metadata(
        SamplePloidyMetadata(name, np.array(ploidy[s]), np.array([100.0, 100.0]), ["1", "X"], False))
    collection.add_sample_read_depth_metadata(SampleReadDepthMetadata(name, depth[s], average[s]))

calling = dict(p_alt=1e-3, p_active=0.2, cnv_coherence_length=1500.0, class_coherence_length=2500.0,
               max_copy_number=C - 1)
denoising = dict(max_bias_factors=D, mapping_error_rate=0.01, psi_t_scale=0.01, psi_s_scale=0.02,
                 depth_correction_tau=10000.0, log_mean_bias_std=0.1, init_ard_rel_unexplained_variance=0.1,
                 num_gc_bins=G, gc_curve_sd=1.0, q_c_expectation_mode="hybrid", enable_bias_factors=True,
                 enable_explicit_gc_bias_modeling=True, active_class_padding_hybrid_mode=800,
                 num_samples_copy_ratio_approx=20, disable_bias_factors_in_active_class=False)
calling_config = g.CopyNumberCallingConfig(**calling)

out = dict(S=S, T=T, D=D, G=G, C=C, calling=calling, denoising=denoising, depth=depth, average_ploidy=average,
           ploidy=ploidy, counts=counts.ravel().tolist(),
           intervals=[[0 if i.contig == "1" else 1, i.start, i.end, i.get_annotation("GC_CONTENT")]
                      for i in intervals])

# Fixed posteriors for the likelihood.
q = rng.uniform(0.05, 1.0, (S, T, C))
log_q_c = np.log(q / q.sum(axis=2, keepdims=True))
active = np.array([(5 <= t < 17) or t > 33 for t in range(T)])

theta = {
    "psi_t_log__": np.log(rng.uniform(0.001, 0.05, T)),
    "log_mean_bias_t": rng.normal(0.0, 0.1, T),
    "W_tu": rng.normal(0.0, 0.2, (T, D)),
    "ard_u_interval__": np.array([-22.0, -24.5]),
    "read_depth_s_log__": np.log(depth) + rng.normal(0.0, 0.02, S),
    "psi_s_log__": np.log(rng.uniform(0.005, 0.05, S)),
    "z_su": rng.normal(0.0, 1.0, (S, D)),
    "z_sg": rng.normal(0.0, 0.3, (S, G)),
}
order = ["psi_t_log__", "log_mean_bias_t", "W_tu", "ard_u_interval__", "read_depth_s_log__", "psi_s_log__",
         "z_su", "z_sg"]
out["theta"] = np.concatenate([np.ravel(theta[n]) for n in order]).tolist()
out["log_q_c"] = np.transpose(log_q_c, (0, 2, 1)).ravel().tolist()
out["active"] = active.tolist()


def new_workspace(mode):
    config = g.DenoisingModelConfig(**dict(denoising, q_c_expectation_mode=mode))
    workspace = g.DenoisingCallingWorkspace(config, calling_config, intervals, counts, names, collection)
    return config, workspace


for mode in ["hybrid", "exact", "marginalize"]:
    config, workspace = new_workspace(mode)
    supplier = g.DefaultDenoisingModelInitializer(config, calling_config, workspace)
    model = DenoisingModel(config, workspace, supplier)
    workspace.log_q_c_stc.set_value(log_q_c)
    workspace.c_map_st.set_value(np.argmax(log_q_c, axis=2).astype(workspace.c_map_st.dtype))
    if mode == "hybrid":
        workspace.active_class_bitmask_t.set_value(active)
    values = [v.name for v in model.value_vars]
    assert sorted(values) == sorted(order), values
    logp = model.compile_logp()(theta)
    grad = model.compile_dlogp()(theta)
    parts = dict(zip(values, np.split(grad, np.cumsum([theta[n].size for n in values])[:-1])))
    out[mode] = dict(logp=float(logp), grad=np.concatenate([parts[n] for n in order]).tolist())
    if mode == "hybrid":
        nodes = [model["log_copy_number_emission_stc"], model["denoised_copy_ratio_st"]]
        evaluate = model.compile_fn(model.replace_rvs_by_values(nodes), inputs=model.value_vars,
                                    on_unused_input="ignore")
        emission, ratios = evaluate(theta)
        out["emission"] = np.transpose(emission, (0, 2, 1)).ravel().tolist()
        out["ratios"] = ratios.ravel().tolist()

# The caller, on a fixed emission table with a deletion and a duplication.
config, workspace = new_workspace("hybrid")
workspace.initialize_copy_number_class_inference_vars()
emission = rng.normal(-6.0, 1.0, (S, T, C))
for s in range(S):
    for t in range(T):
        cn = ploidy[s][0 if t < 28 else 1]
        if s == 0 and 8 <= t < 13:
            cn = 1
        if s == 1 and 18 <= t < 22:
            cn = 3
        if s == 2 and 8 <= t < 13:
            cn = 0
        emission[s, t, cn] += 6.0
out["caller_emission"] = np.transpose(emission, (0, 2, 1)).ravel().tolist()
params = g.HybridInferenceParameters(caller_internal_admixing_rate=0.75, caller_external_admixing_rate=0.9)
temperature = pytensor.shared(np.asarray([1.3]))
caller = HHMMClassAndCopyNumberCaller(calling_config, params, workspace, temperature)
workspace.log_copy_number_emission_stc.set_value(emission)
out["prior_log_q_c"] = np.transpose(workspace.log_q_c_stc.get_value(), (0, 2, 1)).ravel().tolist()
caller.snapshot()
updates = []
for _ in range(3):
    summary = caller.call()
    updates.append([float(np.mean(summary.copy_number_update_s)), float(summary.class_update)])
out["updates"] = updates
out["class_emission"] = workspace.log_class_emission_tk.get_value().ravel().tolist()
caller.finalize()
caller.update_auxiliary_vars()
out["called_log_q_c"] = np.transpose(workspace.log_q_c_stc.get_value(), (0, 2, 1)).ravel().tolist()
out["called_log_q_tau"] = workspace.log_q_tau_tk.get_value().ravel().tolist()
out["called_active"] = workspace.active_class_bitmask_t.get_value().tolist()

with open(sys.argv[1], "w") as f:
    json.dump(out, f)
print("active intervals after calling:", int(np.sum(out["called_active"])), "updates:", updates)
