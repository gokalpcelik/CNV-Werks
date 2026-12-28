// gcnv-torch: GATK germline CNV tools in C++ with libtorch gradients. Run with --help.
#include <torch/version.h>

#include "help.hpp"
#include "model.hpp"
#include "filter.hpp"
#include "ploidy.hpp"
#include "postprocess.hpp"

// ---- the tool ------------------------------------------------------------------

static const char* GCNVKERNEL_VERSION = "0.9";

struct Settings {
    Config model;
    CallingConfig calling;
    Expectation expectation;
    bool enable_bias_factors, gc_modeling;
    uint32_t padding;
    size_t copy_ratio_samples;
};

static Settings read_settings(const Args& args, const std::string& model_dir) {
    Json denoising, calling;
    bool saved = !model_dir.empty();
    if (saved) {
        denoising = Json::parse(read_file(fs::path(model_dir) / "denoising_config.json"));
        calling = Json::parse(read_file(fs::path(model_dir) / "calling_config.json"));
        ensure(!denoising.at("disable_bias_factors_in_active_class").flag, "unsupported model option");
    }
    // In case mode the model supplies a value, otherwise the argument or its default.
    auto real = [&](const Json& j, const char* key, const char* argument, double fallback) {
        return saved ? j.at(key).number : args.real(argument, fallback);
    };
    Settings s;
    s.enable_bias_factors = saved ? denoising.at("enable_bias_factors").flag : args.flag("enable-bias-factors", true);
    s.gc_modeling = saved ? denoising.at("enable_explicit_gc_bias_modeling").flag : args.has("annotated-intervals");
    size_t factors = size_t(real(denoising, "max_bias_factors", "max-bias-factors", 6));
    s.model = {s.enable_bias_factors ? factors : 0,
               s.gc_modeling ? size_t(real(denoising, "num_gc_bins", "num-gc-bins", 20)) : 0,
               args.real("mapping-error-rate", 0.01),
               real(denoising, "psi_t_scale", "interval-psi-scale", 0.01),
               args.real("sample-psi-scale", 0.01),
               args.real("depth-correction-tau", 10000),
               real(denoising, "log_mean_bias_std", "log-mean-bias-standard-deviation", 0.1),
               real(denoising, "init_ard_rel_unexplained_variance", "init-ard-rel-unexplained-variance", 0.1),
               real(denoising, "gc_curve_sd", "gc-curve-standard-deviation", 1.0)};
    s.calling = {args.real("p-alt", 5e-4), real(calling, "p_active", "p-active", 0.1), args.real("cnv-coherence-length", 10000),
                 real(calling, "class_coherence_length", "class-coherence-length", 10000), args.count("max-copy-number", 5)};
    std::string mode = args.has("copy-number-posterior-expectation-mode") ? args.required("copy-number-posterior-expectation-mode") : "hybrid";
    for (char& c : mode) c = std::tolower(c);
    ensure(mode == "map" || mode == "exact" || mode == "hybrid", "unknown expectation mode " + mode);
    s.expectation = mode == "map" ? Expectation::Map : mode == "exact" ? Expectation::Exact : Expectation::Hybrid;
    s.padding = uint32_t(real(denoising, "active_class_padding_hybrid_mode", "active-class-padding-hybrid-mode", 50000));
    s.copy_ratio_samples = args.count("num-samples-copy-ratio-approx", 200);
    return s;
}

static void write_intervals(const fs::path& path, const IntervalTable& list) {
    std::string s;
    for (auto& line : list.dictionary.header) s += line + "\n";
    s += list.gc.empty() ? "CONTIG\tSTART\tEND\n" : "CONTIG\tSTART\tEND\tGC_CONTENT\n";
    char gc[32];
    for (size_t t = 0; t < list.intervals.size(); ++t) {
        auto& i = list.intervals[t];
        s += list.dictionary.names[i.contig] + "\t" + std::to_string(i.start) + "\t" + std::to_string(i.end);
        if (!list.gc.empty()) {
            snprintf(gc, sizeof gc, "\t%.6f", list.gc[t]);
            s += gc;
        }
        s += "\n";
    }
    write_file(path, s);
}

static void write_configs(const fs::path& dir, const Settings& s) {
    auto b = [](bool v) { return std::string(v ? "true" : "false"); };
    auto i = [](size_t v) { return std::to_string(v); };
    const Config& c = s.model;
    const CallingConfig& k = s.calling;
    const char* mode = s.expectation == Expectation::Map ? "\"map\"" : s.expectation == Expectation::Exact ? "\"exact\"" : "\"hybrid\"";
    auto json = [&](const std::vector<std::pair<std::string, std::string>>& entries) {
        std::string out = "{\n";
        for (size_t n = 0; n < entries.size(); ++n)
            out += " \"" + entries[n].first + "\": " + entries[n].second + (n + 1 < entries.size() ? ",\n" : "\n");
        return out + "}\n";
    };
    write_file(dir / "gcnvkernel_version.json", json({{"version", std::string("\"") + GCNVKERNEL_VERSION + "\""}}));
    write_file(dir / "denoising_config.json",
               json({{"active_class_padding_hybrid_mode", i(s.padding)}, {"depth_correction_tau", py_float(c.depth_correction_tau)},
                     {"disable_bias_factors_in_active_class", "false"}, {"enable_bias_factors", b(s.enable_bias_factors)},
                     {"enable_explicit_gc_bias_modeling", b(s.gc_modeling)}, {"gc_curve_sd", py_float(c.gc_curve_sd)},
                     {"init_ard_rel_unexplained_variance", py_float(c.init_ard_rel_unexplained_variance)},
                     {"log_mean_bias_std", py_float(c.log_mean_bias_std)}, {"mapping_error_rate", py_float(c.mapping_error_rate)},
                     {"max_bias_factors", i(c.bias_factors)}, {"num_gc_bins", i(s.gc_modeling ? c.gc_bins : 20)},
                     {"num_samples_copy_ratio_approx", i(s.copy_ratio_samples)}, {"psi_s_scale", py_float(c.psi_s_scale)},
                     {"psi_t_scale", py_float(c.psi_t_scale)}, {"q_c_expectation_mode", mode}}));
    write_file(dir / "calling_config.json",
               json({{"class_coherence_length", py_float(k.class_coherence_length)},
                     {"cnv_coherence_length", py_float(k.cnv_coherence_length)}, {"max_copy_number", i(k.max_copy_number)},
                     {"num_calling_processes", "1"}, {"num_copy_number_classes", "2"},
                     {"num_copy_number_states", i(k.max_copy_number + 1)}, {"p_active", py_float(k.p_active)},
                     {"p_alt", py_float(k.p_alt)}}));
}

struct Variable {
    const char* name;
    size_t offset, rows, cols;  // cols == 0: vector
};

static std::vector<Variable> global_variables(const Layout& l) {
    std::vector<Variable> out = {{"psi_t_log__", l.psi_t(), l.t, 0}, {"log_mean_bias_t", l.bias_t(), l.t, 0}};
    if (l.d > 0) {
        out.push_back({"W_tu", l.w_tu(), l.t, l.d});
        out.push_back({"ard_u_interval__", l.ard_u(), l.d, 0});
    }
    return out;
}

static std::vector<double> stds(const MeanField& a, size_t from, size_t size) {
    std::vector<double> out;
    for (size_t i = from; i < from + size; ++i) out.push_back(a.std_of(i));
    return out;
}

static void write_model(const fs::path& dir, const Model& model, const MeanField& a, const Settings& s, const IntervalTable& list) {
    fs::create_directories(dir);
    write_configs(dir, s);
    write_intervals(dir / "interval_list.tsv", list);
    write_array(dir / "log_q_tau_tk.tsv", model.log_q_tau.data(), model.log_q_tau.size(), 2);
    for (auto& v : global_variables(model.layout)) {
        size_t size = v.rows * std::max<size_t>(v.cols, 1);
        auto sd = stds(a, v.offset, size);
        write_array(dir / ("mu_" + std::string(v.name) + ".tsv"), &a.mu[v.offset], size, v.cols);
        write_array(dir / ("std_" + std::string(v.name) + ".tsv"), sd.data(), size, v.cols);
    }
}

static void write_calls(const fs::path& dir, Model& model, const MeanField& a, const Settings& settings, const IntervalTable& list,
                        const std::vector<std::string>& names) {
    fs::create_directories(dir);
    write_configs(dir, settings);
    write_intervals(dir / "interval_list.tsv", list);
    auto [mean, sd] = model.copy_ratios(a, settings.copy_ratio_samples);
    const Layout l = model.layout;
    size_t c_n = model.states();
    std::vector<std::tuple<std::string, size_t, size_t>> variables = {{"psi_s_log__", l.psi_s(), 1}, {"read_depth_s_log__", l.depth_s(), 1}};
    if (l.d > 0) variables.push_back({"z_su", l.z_su(), l.d});
    if (l.g > 0) variables.push_back({"z_sg", l.z_sg(), l.g});
    parallel_for(names.size(), [&](size_t s) {
        fs::path out = dir / ("SAMPLE_" + std::to_string(s));
        fs::create_directories(out);
        std::string rg = "@RG\tID:GATKCopyNumber\tSM:" + names[s];
        write_file(out / "sample_name.txt", names[s] + "\n");
        for (auto& [variable, offset, size] : variables) {
            auto deviations = stds(a, offset + s * size, size);
            write_array(out / ("mu_" + variable + ".tsv"), &a.mu[offset + s * size], size, 0, rg);
            write_array(out / ("std_" + variable + ".tsv"), deviations.data(), size, 0, rg);
        }
        auto table = [&](const char* file, const std::vector<double>& values) {
            std::string text = rg + "\n";
            for (size_t c = 0; c < c_n; ++c) text += (c ? "\t" : "") + std::string("COPY_NUMBER_") + std::to_string(c);
            text += "\n";
            std::vector<double> row(c_n);
            for (size_t t = 0; t < l.t; ++t) {
                for (size_t c = 0; c < c_n; ++c) row[c] = values[(s * c_n + c) * l.t + t];
                push_rows(text, row.data(), c_n, c_n);
            }
            write_file(out / file, text);
        };
        table("log_q_c_tc.tsv", model.log_q_c);
        table("log_c_emission_tc.tsv", model.log_emission);
        std::string base = "@CO\tshape:(" + std::to_string(l.t) + ",)\n@CO\tdtype:uint16\n" + rg + "\nBASELINE_COPY_NUMBER\n";
        for (size_t t = 0; t < l.t; ++t) base += std::to_string(model.baseline_of(s, t)) + "\n";
        write_file(out / "baseline_copy_number_t.tsv", base);
        write_array(out / "mu_denoised_copy_ratio_t.tsv", &mean[s * l.t], l.t, 0, rg);
        write_array(out / "std_denoised_copy_ratio_t.tsv", &sd[s * l.t], l.t, 0, rg);
    });
}

static void germline_cnv_caller(const Args& args) {
    auto started = Clock::now();
    auto inputs = args.all("input");
    ensure(!inputs.empty(), "missing required argument -I");
    fs::path output = args.required("output");
    std::string prefix = args.required("output-prefix"), run_mode = args.required("run-mode");
    ensure(run_mode == "COHORT" || run_mode == "CASE", "--run-mode must be COHORT or CASE");
    bool is_case = run_mode == "CASE";
    std::string model_dir = args.has("model") ? args.required("model") : "";
    if (is_case) {
        ensure(!model_dir.empty(), "--model is required in case mode");
        for (auto* name : {"intervals", "annotated-intervals", "max-bias-factors", "interval-psi-scale",
                           "log-mean-bias-standard-deviation", "init-ard-rel-unexplained-variance", "enable-bias-factors",
                           "num-gc-bins", "gc-curve-standard-deviation", "active-class-padding-hybrid-mode", "p-active",
                           "class-coherence-length"})
            ensure(!args.has(name), std::string("--") + name + " comes from the model in case mode");
    } else {
        ensure(model_dir.empty(), "starting a cohort run from a model is not supported");
        ensure(inputs.size() > 1, "at least two samples are needed in cohort mode");
    }
    Settings settings = read_settings(args, model_dir);
    ensure(settings.calling.max_copy_number < MAX_STATES, "--max-copy-number is too large");

    IntervalTable list;
    if (is_case) {
        list = read_interval_table(fs::path(model_dir) / "interval_list.tsv", nullptr, true);
    } else {
        ReadCounts first = read_counts(inputs[0]);
        list.dictionary = first.dictionary;
        std::vector<Interval> wanted;
        for (auto& path : args.all("intervals")) {
            bool tsv = fs::path(path).extension() == ".tsv";
            auto t = read_interval_table(path, &first.dictionary, tsv);
            wanted.insert(wanted.end(), t.intervals.begin(), t.intervals.end());
        }
        list.intervals = args.has("intervals") ? sort_and_merge(wanted) : first.intervals;
        if (args.has("annotated-intervals")) {
            auto annotated = read_interval_table(args.required("annotated-intervals"), nullptr, true);
            ensure(!annotated.gc.empty(), "the annotated intervals have no GC_CONTENT column");
            ensure(annotated.dictionary.names == first.dictionary.names, "annotated intervals use another reference");
            std::map<Interval, double> gc;
            for (size_t i = 0; i < annotated.intervals.size(); ++i) gc[annotated.intervals[i]] = annotated.gc[i];
            for (auto& i : list.intervals) {
                ensure(gc.count(i), "an interval is missing from the annotated intervals");
                list.gc.push_back(gc[i]);
            }
        }
    }
    size_t t_n = list.intervals.size();
    ensure(t_n > 1, "at least two intervals are needed");
    ensure(!settings.gc_modeling || !list.gc.empty(), "the model needs GC content for its intervals");

    std::vector<std::string> names;
    std::vector<double> counts;
    std::set<std::string> seen;
    for (auto& path : inputs) {
        ReadCounts sample = read_counts(path);
        ensure(seen.insert(sample.sample).second, "sample " + sample.sample + " appears twice");
        if (sample.intervals == list.intervals) {
            counts.insert(counts.end(), sample.counts.begin(), sample.counts.end());
        } else {
            std::map<Interval, double> at;
            for (size_t i = 0; i < sample.intervals.size(); ++i) at[sample.intervals[i]] = sample.counts[i];
            for (auto& i : list.intervals) {
                ensure(at.count(i), path + " does not contain all specified intervals");
                counts.push_back(at[i]);
            }
        }
        names.push_back(sample.sample);
    }
    auto ploidy = read_ploidy_calls(args.required("contig-ploidy-calls"));

    std::vector<uint32_t> contigs;
    std::vector<size_t> contig_of;
    for (auto& i : list.intervals) {
        size_t j = std::find(contigs.begin(), contigs.end(), i.contig) - contigs.begin();
        if (j == contigs.size()) contigs.push_back(i.contig);
        contig_of.push_back(j);
    }
    std::vector<double> depth, average;
    std::vector<std::vector<size_t>> baseline;
    for (auto& name : names) {
        ensure(ploidy.count(name), "no ploidy calls for sample " + name);
        SamplePloidy& p = ploidy[name];
        depth.push_back(p.depth);
        average.push_back(p.average_ploidy);
        std::vector<size_t> row;
        for (uint32_t c : contigs) {
            auto& contig = list.dictionary.names[c];
            ensure(p.contigs.count(contig), "no ploidy for " + contig + " in " + name);
            ensure(p.contigs[contig] <= settings.calling.max_copy_number, "ploidy exceeds --max-copy-number");
            row.push_back(p.contigs[contig]);
        }
        baseline.push_back(row);
    }
    std::vector<Position> positions;
    for (size_t t = 0; t < t_n; ++t) {
        auto& i = list.intervals[t];
        positions.push_back({i.contig, i.start, i.end, list.gc.empty() ? 0.0 : list.gc[t]});
    }

    uint64_t seed = args.count("random-seed", 1984);
    Model model(settings.model, settings.calling, positions, counts, depth, average, baseline, contig_of, settings.padding, seed);
    model.emission_samples = args.count("log-emission-samples-per-round", 50);
    model.internal_admixing = args.real("caller-internal-admixing-rate", 0.75);
    model.external_admixing = args.real("caller-external-admixing-rate", 1.0);
    model.update_classes = !is_case;
    MeanField approx = model.initial_approximation();
    std::vector<char> active;
    if (is_case) {
        auto classes = read_values(fs::path(model_dir) / "log_q_tau_tk.tsv");
        ensure(classes.size() == 2 * t_n, "log_q_tau_tk.tsv does not match the model intervals");
        model.log_q_tau = classes;  // the active intervals follow only after the first calling
        for (auto& v : global_variables(model.layout)) {
            size_t size = v.rows * std::max<size_t>(v.cols, 1);
            auto mu = read_values(fs::path(model_dir) / ("mu_" + std::string(v.name) + ".tsv"));
            auto sd = read_values(fs::path(model_dir) / ("std_" + std::string(v.name) + ".tsv"));
            ensure(mu.size() == size && sd.size() == size, std::string("model parameter ") + v.name + " has the wrong size");
            std::copy(mu.begin(), mu.end(), approx.mu.begin() + v.offset);
            for (size_t i = 0; i < size; ++i) approx.rho[v.offset + i] = std::log(std::expm1(sd[i]));
        }
        for (size_t i = 0; i < model.layout.len(); ++i) active.push_back(i >= model.layout.depth_s());
    }
    fprintf(stderr, "%zu samples, %zu intervals, %zu parameters; data loaded in %.1fs\n", names.size(), t_n, model.layout.len(),
            seconds_since(started));

    Params params{args.count("max-advi-iter-first-epoch", 5000), args.count("max-advi-iter-subsequent-epochs", 200),
                  args.count("min-training-epochs", 10), args.count("max-training-epochs", 50),
                  args.count("log-emission-sampling-rounds", 10), args.count("max-calling-iters", 10),
                  args.real("log-emission-sampling-median-rel-error", 0.005), args.real("caller-update-convergence-threshold", 0.001),
                  args.real("convergence-snr-trigger-threshold", 0.1), args.count("convergence-snr-averaging-window", 500),
                  args.count("convergence-snr-countdown-window", 10), true, ""};
    Advi advi(approx, args, seed, active);
    bool numpy_noise = numpy_noise_wanted();
    fprintf(stderr, "random numbers: %s, seed %llu\n", numpy_noise ? "as GATK (NumPy)" : "native", (unsigned long long)seed);
    if (numpy_noise) {
        advi.use_numpy_noise(uint32_t(seed), model.gatk_order());
        model.use_numpy_samples(uint32_t(seed));
    }
    double norm = double(names.size() * t_n);
    fs::path tracking = output / (prefix + "-tracking");
    fs::create_directories(tracking);
    std::vector<double> history;
    if (!is_case) {
        // Warm-up: fit the continuous variables with the copy number summed out.
        Params warm = params;
        warm.min_epochs = warm.max_epochs = 1;
        warm.discrete = false;
        warm.name = "warm-up ";
        model.mode = Expectation::Marginalize;
        run(model, advi, warm, norm, history);
        write_array(tracking / "warm_up_elbo_history.tsv", history.data(), history.size(), 0);
        params.max_iters_first = 0;
        history.clear();
        // GATK compiles a new step function for the main stage, so its noise stream starts again.
        if (numpy_noise) advi.use_numpy_noise(uint32_t(seed), model.gatk_order());
    }
    model.mode = settings.expectation;
    if (run(model, advi, params, norm, history))
        fprintf(stderr, "Inference task completed successfully and convergence achieved.\n");
    else
        fprintf(stderr, "warning: inference task completed but convergence was not achieved\n");
    write_array(tracking / (is_case ? "elbo_history.tsv" : "main_elbo_history.tsv"), history.data(), history.size(), 0);
    if (!is_case) write_model(output / (prefix + "-model"), model, advi.approx, settings, list);
    write_calls(output / (prefix + "-calls"), model, advi.approx, settings, list, names);
    fprintf(stderr, "total %.1fs\n", seconds_since(started));
}

// Compares logp and gradient with the values gcnvkernel gave on the toy problem.
static bool check(const std::string& path) {
    Json r = Json::parse(read_file(path));
    auto get = [&](const char* group, const char* key) { return r.at(group).at(key).number; };
    auto size = [&](const char* key) { return size_t(r.at(key).number); };
    std::vector<Position> positions;
    std::vector<size_t> contig_of;
    for (auto& i : r.at("intervals").items) {
        auto v = i.numbers();
        positions.push_back({uint32_t(v[0]), uint32_t(v[1]), uint32_t(v[2]), v[3]});
        contig_of.push_back(size_t(v[0]));
    }
    auto ploidy = r.at("ploidy").numbers();
    std::vector<std::vector<size_t>> baseline;
    for (size_t s = 0; s < size("S"); ++s) baseline.push_back({size_t(ploidy[2 * s]), size_t(ploidy[2 * s + 1])});
    Model m({size("D"), size("G"), get("denoising", "mapping_error_rate"), get("denoising", "psi_t_scale"),
             get("denoising", "psi_s_scale"), get("denoising", "depth_correction_tau"), get("denoising", "log_mean_bias_std"),
             get("denoising", "init_ard_rel_unexplained_variance"), get("denoising", "gc_curve_sd")},
            {get("calling", "p_alt"), get("calling", "p_active"), get("calling", "cnv_coherence_length"),
             get("calling", "class_coherence_length"), size("C") - 1},
            positions, r.at("counts").numbers(), r.at("depth").numbers(), r.at("average_ploidy").numbers(), baseline, contig_of,
            uint32_t(get("denoising", "active_class_padding_hybrid_mode")), 1);
    auto theta = r.at("theta").numbers();
    m.log_q_c = r.at("log_q_c").numbers();
    m.update_auxiliary();
    auto active = r.at("active").numbers();
    for (size_t t = 0; t < active.size(); ++t) m.active[t] = active[t] > 0;
    bool ok = true;
    const std::pair<const char*, Expectation> modes[] = {
        {"hybrid", Expectation::Hybrid}, {"exact", Expectation::Exact}, {"marginalize", Expectation::Marginalize}};
    for (auto& [name, mode] : modes) {
        m.mode = mode;
        std::vector<double> grad(theta.size());
        double logp = m.logp_grad(theta, grad), expected = r.at(name).at("logp").number;
        auto reference = r.at(name).at("grad").numbers();
        double worst = 0;
        for (size_t i = 0; i < grad.size(); ++i)
            worst = std::max(worst, std::abs(grad[i] - reference[i]) / std::max(std::abs(reference[i]), 1.0));
        bool pass = std::abs(logp - expected) <= 1e-8 * std::abs(expected) && worst <= 5e-7;
        ok = ok && pass;
        printf("%s: logp difference %.2e, worst gradient difference %.2e: %s\n", name, logp - expected, worst, pass ? "ok" : "FAIL");
    }
    return ok;
}

// Removes "name VALUE" from the arguments, whatever the tool.
static bool take(std::vector<std::string>& args, const std::string& name, std::string& value) {
    auto at = std::find(args.begin(), args.end(), name);
    if (at == args.end()) return false;
    ensure(at + 1 != args.end(), name + " needs a value");
    value = *(at + 1);
    args.erase(at, at + 2);
    return true;
}

static size_t whole_number(const std::string& name, const std::string& text) {
    ensure(!text.empty() && text.find_first_not_of("0123456789") == std::string::npos && text.size() < 10,
           name + " needs a whole number, not '" + text + "'");
    return std::stoul(text);
}

// --device and --block-size take precedence over GCNV_DEVICE and GCNV_BLOCK.
static void set_compute_options(std::vector<std::string>& args) {
    std::string value;
    if (take(args, "--threads", value)) {
        THREADS = int(whole_number("--threads", value));
        ensure(THREADS > 0, "--threads must be at least 1");
    }
    if (take(args, "--device", value)) setenv("GCNV_DEVICE", value.c_str(), 1);
    if (take(args, "--block-size", value)) setenv("GCNV_BLOCK", value.c_str(), 1);
    if (const char* block = std::getenv("GCNV_BLOCK")) whole_number("the block size", block);
    if (const char* env = std::getenv("GCNV_DEVICE")) {
        std::string device = env;
        ensure(device == "cpu" || device == "cuda", "the device must be cpu or cuda, not '" + device + "'");
        ensure(device == "cpu" || torch::cuda::is_available(),
               "cuda was requested but is not available: use gcnv-torch-cuda on a machine with an NVIDIA GPU");
    }
}

int main(int argc, char** argv) {
    std::string program = fs::path(argv[0]).filename().string();
    try {
        std::vector<std::string> args(argv + 1, argv + argc);
        if (args.empty()) {
            print_overview(program);
            return 1;
        }
        std::string tool = args[0];
        args.erase(args.begin());
        const Tool* known = nullptr;
        for (const Tool* t : {&filter_tool(), &ploidy_tool(), &caller_tool(), &postprocess_tool()})
            if (tool == t->name) known = t;
        auto wants_help = [](const std::string& a) { return a == "--help" || a == "-h"; };
        if (wants_help(tool) || tool == "help") {
            print_overview(program);
            return 0;
        }
        if (tool == "--version") {
            printf("%s: follows GATK 4.7.0.0 (gcnvkernel %s), libtorch %s\n", program.c_str(), GCNVKERNEL_VERSION, TORCH_VERSION);
            return 0;
        }
        if (std::any_of(args.begin(), args.end(), wants_help)) {
            if (known) print_help(*known, program);
            else print_overview(program);
            return 0;
        }
        ensure(known || tool == "Check" || tool == "CheckPloidy", "unknown tool " + tool + " (see --help)");
        set_compute_options(args);
        torch::set_num_threads(THREADS);
        if (tool == "Check") {
            ensure(args.size() == 1, "usage: " + program + " Check REFERENCE.json");
            return check(args[0]) ? 0 : 1;
        }
        if (tool == "CheckPloidy") return check_ploidy() ? 0 : 1;
        if (args.empty()) {
            print_help(*known, program);
            return 1;
        }
        Args parsed = Args::parse(args, known->arguments());
        if (known == &filter_tool()) filter_intervals(parsed);
        else if (known == &ploidy_tool()) determine_ploidy(parsed);
        else if (known == &caller_tool()) germline_cnv_caller(parsed);
        else postprocess_calls(parsed);
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
