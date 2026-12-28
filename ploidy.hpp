// DetermineGermlineContigPloidy: the model (logp differentiated by libtorch's
// autograd), its sampler and caller, and the cohort and case tool.
// Unconstrained variables: log mean_bias_j (J), log psi_j (J), log psi_s (S).
#pragma once
#include <torch/torch.h>

#include <memory>
#include <numeric>

#include "filter.hpp"
#include "infer.hpp"

struct PloidyConfig {
    double mean_bias_sd, psi_j_scale, psi_s_scale, mapping_error_rate;
};

struct PloidyModel {
    static constexpr size_t CHUNKS = 64;  // fixed random streams

    PloidyConfig config;
    size_t samples, contigs, states, emission_samples;
    std::vector<double> t, n, total, log_prior, log_q, ln_factorial;
    double admixing;
    std::mt19937_64 rng;
    // As in GATK: its emission sampler's stream is seeded with the third value of the RandomState.
    std::unique_ptr<numpy::Pcg64> emission_rng;

    void use_numpy_samples(uint32_t seed) { emission_rng = std::make_unique<numpy::Pcg64>(numpy::function_seed(seed, 2), 0); }

    PloidyModel(PloidyConfig config, const std::vector<double>& intervals_per_contig, const std::vector<std::vector<double>>& counts,
                const std::vector<std::vector<double>>& priors, size_t emission_samples, double admixing, uint64_t seed)
        : config(config), samples(counts.size()), contigs(intervals_per_contig.size()), states(priors[0].size()),
          emission_samples(emission_samples), t(intervals_per_contig), admixing(admixing), rng(seed) {
        for (auto& row : priors)
            for (double p : row) log_prior.push_back(std::log(std::max(p, EPS)));
        for (size_t s = 0; s < samples; ++s) log_q.insert(log_q.end(), log_prior.begin(), log_prior.end());
        for (auto& row : counts) {
            double sum = 0;
            for (double c : row) {
                n.push_back(c);
                ln_factorial.push_back(std::lgamma(c + 1));
                sum += c;
            }
            total.push_back(sum);
        }
    }

    size_t dim() const { return 2 * contigs + samples; }
    size_t emission_len() const { return samples * contigs * states; }

    std::vector<double> mean_ploidy() const {
        std::vector<double> out;
        for (size_t i = 0; i < log_q.size(); i += states) {
            double m = 0;
            for (size_t k = 0; k < states; ++k) m += std::exp(log_q[i + k]) * double(k);
            out.push_back(m);
        }
        return out;
    }

    std::vector<double> error_fraction() const {
        double all = 0;
        for (double v : t) all += v;
        std::vector<double> out;
        for (double v : t) out.push_back(config.mapping_error_rate * v / all);
        return out;
    }

    double logp_grad(const std::vector<double>& theta, std::vector<double>& grad) const {
        int64_t s_n = samples, j_n = contigs, k_n = states;
        auto tensor = [](std::vector<double> v, std::vector<int64_t> shape) {
            return torch::from_blob(v.data(), shape, torch::kFloat64).clone();
        };
        auto x = tensor(theta, {int64_t(theta.size())}).set_requires_grad(true);
        auto log_bias = x.narrow(0, 0, j_n), log_psi_j = x.narrow(0, j_n, j_n), log_psi_s = x.narrow(0, 2 * j_n, s_n);
        auto bias = log_bias.exp(), psi_j = log_psi_j.exp(), psi_s = log_psi_s.exp();
        std::vector<double> ks;
        for (int64_t k = 0; k < k_n; ++k) ks.push_back(double(k));
        auto intervals = tensor(t, {j_n});
        auto gamma = tensor(mean_ploidy(), {s_n, j_n}) * intervals * bias;
        auto rest = gamma.sum(1, true) - gamma;
        auto numerator = ((intervals * bias).unsqueeze(1) * tensor(ks, {k_n})).unsqueeze(0);  // 1 x J x K
        auto denominator = rest.unsqueeze(2) + numerator;
        // The numerator is zero wherever the denominator is.
        auto ratio = numerator / torch::where(denominator == 0, torch::ones_like(denominator), denominator);
        auto mu = ((1 - config.mapping_error_rate) * ratio + tensor(error_fraction(), {j_n, 1})) * tensor(total, {s_n, 1, 1});
        auto alpha = (psi_j.unsqueeze(0) + psi_s.unsqueeze(1)).exp().sub(1).reciprocal().clamp_min(EPS).unsqueeze(2);
        auto counts = tensor(n, {s_n, j_n}).unsqueeze(2);
        auto constant = torch::lgamma(counts + alpha) - tensor(ln_factorial, {s_n, j_n}).unsqueeze(2) - torch::lgamma(alpha) + alpha * alpha.log();
        auto cell = constant + torch::xlogy(counts, mu) - (counts + alpha) * (mu + alpha).log();
        std::vector<double> q;
        for (double v : log_q) q.push_back(std::exp(v));
        auto logp = (cell * tensor(q, {s_n, j_n, k_n})).sum();

        // Priors with the log-Jacobians; mean_bias is Normal(1, sd) truncated at 0.
        double sd = config.mean_bias_sd, kept = 0.5 * std::erfc(-1 / (sd * std::sqrt(2.0)));
        logp = logp + (-0.5 * ((bias - 1) / sd).square() - HALF_LN_2PI - std::log(sd) - std::log(kept) + log_bias).sum();
        double rate_j = 1 / config.psi_j_scale, rate_s = 1 / config.psi_s_scale;
        logp = logp + (-rate_j * psi_j + log_psi_j + std::log(rate_j)).sum();
        logp = logp + (-rate_s * psi_s + log_psi_s + std::log(rate_s)).sum();
        logp.backward();
        auto g = x.grad().contiguous();
        std::copy_n(g.data_ptr<double>(), grad.size(), grad.begin());
        return logp.item<double>();
    }

    // Adds the log emission of every sample, contig and ploidy state to `out`.
    void add_emission(const std::vector<double>& theta, const std::vector<double>& ploidy, const std::vector<double>& errors,
                      double* out) const {
        size_t j_n = contigs, k_n = states;
        std::vector<double> bias(j_n), psi_j(j_n), gamma(j_n);
        for (size_t j = 0; j < j_n; ++j) bias[j] = std::exp(theta[j]), psi_j[j] = std::exp(theta[j_n + j]);
        double kept = 1 - config.mapping_error_rate;
        for (size_t s = 0; s < samples; ++s) {
            double psi_s = std::exp(theta[2 * j_n + s]), sum = 0;
            for (size_t j = 0; j < j_n; ++j) sum += gamma[j] = ploidy[s * j_n + j] * t[j] * bias[j];
            for (size_t j = 0; j < j_n; ++j) {
                double v = n[s * j_n + j];
                double alpha = std::max(1 / (std::exp(psi_j[j] + psi_s) - 1), EPS);
                double constant = std::lgamma(v + alpha) - ln_factorial[s * j_n + j] - std::lgamma(alpha) + alpha * std::log(alpha);
                double rest = sum - gamma[j];
                for (size_t k = 0; k < k_n; ++k) {
                    double numerator = t[j] * bias[j] * double(k), denominator = rest + numerator;
                    double ratio = denominator == 0 ? 0 : numerator / denominator;
                    double mu = (kept * ratio + errors[j]) * total[s];
                    double count_term = v == 0 ? 0 : v * std::log(mu);
                    out[(s * j_n + j) * k_n + k] += constant + count_term - (v + alpha) * std::log(mu + alpha);
                }
            }
        }
    }

    std::vector<double> sample_emission(const MeanField& a) {
        // NumPy noise is one serial stream, drawn here; the native generators have one stream per chunk.
        std::vector<uint64_t> seeds;
        std::vector<double> noise;
        if (emission_rng) {
            noise.resize(emission_samples * a.mu.size());
            for (double& v : noise) v = emission_rng->standard_normal();
        } else
            for (size_t c = 0; c < CHUNKS; ++c) seeds.push_back(rng());
        auto ploidy = mean_ploidy();
        auto errors = error_fraction();
        std::vector<double> sd;
        for (size_t i = 0; i < a.mu.size(); ++i) sd.push_back(a.std_of(i));
        std::vector<std::vector<double>> partial(CHUNKS, std::vector<double>(emission_len(), 0));
        parallel_for(CHUNKS, [&](size_t chunk) {
            std::mt19937_64 random(emission_rng ? 0 : seeds[chunk]);
            std::normal_distribution<double> normal;
            std::vector<double> theta(sd.size());
            size_t base = emission_samples / CHUNKS, extra = emission_samples % CHUNKS;
            size_t first = chunk * base + std::min(chunk, extra), count = base + (chunk < extra);
            for (size_t d = 0; d < count; ++d) {
                for (size_t i = 0; i < theta.size(); ++i)
                    theta[i] = a.mu[i] + sd[i] * (emission_rng ? noise[(first + d) * theta.size() + i] : normal(random));
                add_emission(theta, ploidy, errors, partial[chunk].data());
            }
        });
        std::vector<double> mean(emission_len(), 0);
        for (auto& p : partial)
            for (size_t i = 0; i < mean.size(); ++i) mean[i] += p[i];
        for (double& v : mean) v /= double(emission_samples);
        return mean;
    }

    void begin_calling() {}
    void end_calling() {}

    double call(const std::vector<double>& emission, double) {
        double new_weight = std::log(admixing), old_weight = std::log(1 - admixing), distance = 0;
        std::vector<double> joint(states);
        size_t rows = log_q.size() / states;
        for (size_t r = 0; r < rows; ++r) {
            for (size_t k = 0; k < states; ++k) joint[k] = log_prior[(r % contigs) * states + k] + emission[r * states + k];
            double sum = logsumexp(joint.data(), states), squared = 0;
            for (size_t k = 0; k < states; ++k) {
                double& old = log_q[r * states + k];
                double mixed = logaddexp(joint[k] - sum + new_weight, old + old_weight);
                squared += std::pow(std::sqrt(std::exp(mixed)) - std::sqrt(std::exp(old)), 2);
                old = mixed;
            }
            distance += std::sqrt(squared) / std::sqrt(2.0);
        }
        return distance / double(rows);
    }
};

// Contig priors, padded to the same number of states and normalised.
inline std::map<std::string, std::vector<double>> read_priors(const fs::path& path) {
    auto rows = read_rows(path);
    auto& header = rows[0];
    ensure(header.size() >= 2 && header[0] == "CONTIG_NAME", "ploidy prior table must start with CONTIG_NAME");
    std::vector<size_t> ploidies;
    size_t states = 0;
    for (size_t i = 1; i < header.size(); ++i) {
        ensure(header[i].rfind("PLOIDY_PRIOR_", 0) == 0, "unexpected column " + header[i]);
        ploidies.push_back(std::stoul(header[i].substr(13)));
        states = std::max(states, ploidies.back() + 1);
    }
    std::map<std::string, std::vector<double>> out;
    for (size_t r = 1; r < rows.size(); ++r) {
        ensure(rows[r].size() == header.size(), "bad ploidy prior row");
        std::vector<double> p(states, 0);
        double sum = 0;
        for (size_t i = 0; i < ploidies.size(); ++i) sum += p[ploidies[i]] = to_double(rows[r][i + 1]);
        ensure(sum > 0, "priors of " + rows[r][0] + " are not probabilities");
        if (std::abs(sum - 1) >= 1e-10)
            for (double& v : p) v /= sum;
        out[rows[r][0]] = p;
    }
    return out;
}

inline void determine_ploidy(const Args& args) {
    torch::set_num_threads(1);  // the graph is far too small to split
    auto inputs = args.all("input");
    ensure(!inputs.empty(), "missing required argument -I");
    fs::path output = args.required("output");
    std::string prefix = args.required("output-prefix"), model_dir = args.has("model") ? args.required("model") : "";
    bool is_case = !model_dir.empty();

    Dictionary dictionary;
    std::vector<Interval> intervals;
    std::map<std::string, std::vector<double>> priors;
    if (is_case) {
        ensure(!args.has("contig-ploidy-priors") && !args.has("intervals"), "in case mode priors and -L come from the model");
        auto list = read_interval_table(fs::path(model_dir) / "interval_list.tsv", nullptr, true);
        dictionary = list.dictionary;
        intervals = list.intervals;
        priors = read_priors(fs::path(model_dir) / "contig_ploidy_prior.tsv");
    } else {
        ensure(inputs.size() >= 2, "at least two samples are needed in cohort mode");
        priors = read_priors(args.required("contig-ploidy-priors"));
        ReadCounts first = read_counts(inputs[0]);
        dictionary = first.dictionary;
        std::vector<Interval> wanted;
        for (auto& path : args.all("intervals")) {
            auto list = read_interval_table(path, &dictionary, fs::path(path).extension() == ".tsv");
            wanted.insert(wanted.end(), list.intervals.begin(), list.intervals.end());
        }
        intervals = args.has("intervals") ? sort_and_merge(wanted) : first.intervals;
    }

    std::vector<uint32_t> contigs;
    std::vector<size_t> contig_of;
    std::vector<double> sizes;
    for (auto& i : intervals) {
        size_t j = std::find(contigs.begin(), contigs.end(), i.contig) - contigs.begin();
        if (j == contigs.size()) contigs.push_back(i.contig), sizes.push_back(0);
        contig_of.push_back(j);
        sizes[j] += 1;
    }
    std::vector<std::vector<double>> prior_rows, counts;
    for (uint32_t c : contigs) {
        ensure(priors.count(dictionary.names[c]), "no ploidy prior for " + dictionary.names[c]);
        prior_rows.push_back(priors[dictionary.names[c]]);
    }
    std::vector<std::string> names;
    std::set<std::string> seen;
    for (auto& path : inputs) {
        ReadCounts sample = read_counts(path);
        ensure(seen.insert(sample.sample).second, "sample " + sample.sample + " appears twice");
        auto values = subset_counts(sample, intervals, path);
        std::vector<double> row(contigs.size(), 0);
        for (size_t i = 0; i < values.size(); ++i) row[contig_of[i]] += values[i];
        counts.push_back(row);
        names.push_back(sample.sample);
    }

    PloidyConfig config{is_case ? 1.0 : args.real("mean-bias-standard-deviation", 1.0),
                        is_case ? 0.001 : args.real("global-psi-scale", 0.001), args.real("sample-psi-scale", 0.0001),
                        args.real("mapping-error-rate", 0.3)};
    uint64_t seed = args.count("random-seed", 1984);
    PloidyModel model(config, sizes, counts, prior_rows, args.count("log-emission-samples-per-round", 2000),
                      args.real("caller-external-admixing-rate", 0.75), seed);
    size_t j_n = contigs.size();
    // PyMC's initial point: mean_bias 1, psi at its scale, sigma = softplus(0).
    MeanField approx{std::vector<double>(model.dim(), 0), std::vector<double>(model.dim(), 0)};
    for (size_t j = 0; j < j_n; ++j) approx.mu[j_n + j] = std::log(config.psi_j_scale);
    for (size_t s = 0; s < names.size(); ++s) approx.mu[2 * j_n + s] = std::log(config.psi_s_scale);
    const std::pair<size_t, const char*> globals[] = {{0, "mean_bias_j_interval__"}, {j_n, "psi_j_log__"}};
    std::vector<char> active;
    if (is_case) {
        for (auto& [offset, name] : globals) {
            auto mu = read_values(fs::path(model_dir) / ("mu_" + std::string(name) + ".tsv"));
            auto sd = read_values(fs::path(model_dir) / ("std_" + std::string(name) + ".tsv"));
            ensure(mu.size() == j_n && sd.size() == j_n, std::string("model parameter ") + name + " has the wrong size");
            for (size_t j = 0; j < j_n; ++j) approx.mu[offset + j] = mu[j], approx.rho[offset + j] = std::log(std::expm1(sd[j]));
        }
        for (size_t i = 0; i < model.dim(); ++i) active.push_back(i >= 2 * j_n);
    }

    Advi advi(approx, args, seed, active, AdviDefaults{0.05, 0.999, 2.0, 5000});
    bool numpy_noise = numpy_noise_wanted();
    fprintf(stderr, "random numbers: %s, seed %llu\n", numpy_noise ? "as GATK (NumPy)" : "native", (unsigned long long)seed);
    if (numpy_noise) {
        std::vector<size_t> order(model.dim());  // GATK has the same order: mean_bias_j, psi_j, psi_s
        std::iota(order.begin(), order.end(), 0);
        advi.use_numpy_noise(uint32_t(seed), std::move(order));
        model.use_numpy_samples(uint32_t(seed));
    }
    Params params{args.count("max-advi-iter-first-epoch", 1000), args.count("max-advi-iter-subsequent-epochs", 1000),
                  args.count("min-training-epochs", 20), args.count("max-training-epochs", 100),
                  args.count("log-emission-sampling-rounds", 100), args.count("max-calling-iters", 1),
                  args.real("log-emission-sampling-median-rel-error", 0.0005), args.real("caller-update-convergence-threshold", 0.001),
                  args.real("convergence-snr-trigger-threshold", 0.1), args.count("convergence-snr-averaging-window", 5000),
                  args.count("convergence-snr-countdown-window", 10), true, ""};
    std::vector<double> history;
    if (run(model, advi, params, double(names.size() * j_n), history))
        fprintf(stderr, "Inference task completed successfully and convergence achieved.\n");
    else
        fprintf(stderr, "warning: inference task completed but convergence was not achieved\n");

    const MeanField& a = advi.approx;
    if (!is_case) {
        fs::path dir = output / (prefix + "-model");
        fs::create_directories(dir);
        for (auto& [offset, name] : globals) {
            std::vector<double> sd;
            for (size_t j = 0; j < j_n; ++j) sd.push_back(a.std_of(offset + j));
            write_array(dir / ("mu_" + std::string(name) + ".tsv"), &a.mu[offset], j_n, 0);
            write_array(dir / ("std_" + std::string(name) + ".tsv"), sd.data(), j_n, 0);
        }
        write_file(dir / "gcnvkernel_version.json", "{\n \"version\": \"0.9\"\n}\n");
        write_file(dir / "ploidy_config.json", "{\n \"mapping_error_rate\": " + py_float(config.mapping_error_rate) +
                                                   ",\n \"mean_bias_sd\": " + py_float(config.mean_bias_sd) + ",\n \"psi_j_scale\": " +
                                                   py_float(config.psi_j_scale) + ",\n \"psi_s_scale\": " + py_float(config.psi_s_scale) + "\n}\n");
        std::string list;
        for (auto& line : dictionary.header) list += line + "\n";
        list += "CONTIG\tSTART\tEND\n";
        for (auto& i : intervals) list += dictionary.names[i.contig] + "\t" + std::to_string(i.start) + "\t" + std::to_string(i.end) + "\n";
        write_file(dir / "interval_list.tsv", list);
        fs::copy_file(args.required("contig-ploidy-priors"), dir / "contig_ploidy_prior.tsv", fs::copy_options::overwrite_existing);
    }

    size_t k_n = model.states;
    for (size_t s = 0; s < names.size(); ++s) {
        fs::path dir = output / (prefix + "-calls") / ("SAMPLE_" + std::to_string(s));
        fs::create_directories(dir);
        std::string rg = "@RG\tID:GATKCopyNumber\tSM:" + names[s], table = rg + "\nCONTIG\tPLOIDY\tPLOIDY_GQ\n";
        double copies = 0, all = 0, reads = 0;
        for (size_t j = 0; j < j_n; ++j) {
            const double* q = &model.log_q[(s * j_n + j) * k_n];
            size_t best = std::max_element(q, q + k_n) - q;
            double second = -std::numeric_limits<double>::infinity();
            for (size_t k = 0; k < k_n; ++k)
                if (k != best) second = std::max(second, q[k]);
            table += dictionary.names[contigs[j]] + "\t" + std::to_string(best) + "\t" + py_float(10 / std::log(10.0) * (q[best] - second)) + "\n";
            copies += sizes[j] * double(best);
            all += sizes[j];
            reads += counts[s][j];
        }
        ensure(copies > 0 && reads > 0, "sample " + names[s] + " has no coverage or no called copies");
        write_file(dir / "contig_ploidy.tsv", table);
        write_file(dir / "global_read_depth.tsv",
                   rg + "\nGLOBAL_READ_DEPTH\tAVERAGE_PLOIDY\n" + py_float(reads / copies) + "\t" + py_float(copies / all) + "\n");
        write_file(dir / "sample_name.txt", names[s] + "\n");
        double mu = a.mu[2 * j_n + s], sd = a.std_of(2 * j_n + s);
        write_array(dir / "mu_psi_s_log__.tsv", &mu, 1, 0, rg);
        write_array(dir / "std_psi_s_log__.tsv", &sd, 1, 0, rg);
    }
}

// logp, gradient and emission against gcnvkernel's values on the toy problem.
inline bool check_ploidy() {
    PloidyModel model({0.01, 0.001, 0.0001, 0.01}, {200, 100, 20}, {{20000, 5200, 40}, {18000, 9100, 0}},
                      {{0.0001, 0.0001, 0.9997, 0.0001}, {0.0, 0.99, 0.01, 0.0}, {0.5, 0.4999, 0.0001, 0.0}}, 8, 0.75, 1);
    std::vector<double> theta = {0.01, -0.02, 0.005, -6.0, -7.0, -5.5, -8.0, -9.0}, grad(8);
    const double expected_grad[] = {-472.49052784061024, 753.0168671583755, -235.32218944699187, 4.4942099307661785,
                                    118.96674621675471,  174.78145352230715, 4.433355322685578,  19.025747077298814};
    const double expected_emission[] = {
        -21919.054387125627, -15.289347046882085, -7.907720273544555, -8.60824179086967,  -10266.12506304776,  -7.79649387649647,
        -67.63862377691885,  -148.9545290834617,  -14.663488252296938, -275.98138676076826, -397.1977695937329, -470.94913628182263,
        -19587.276823947603, -7.8519439170565875, -12.790345096660076, -17.875466044246878, -19817.86027485448, -163.20427291401847,
        -7.514929138082152,  -24.838361964463274, -16.359689869790092, -400.6342594063354,  -532.3204869023805, -611.3666235040871};
    double logp = model.logp_grad(theta, grad), worst = 0, worst_emission = 0;
    for (size_t i = 0; i < 8; ++i) worst = std::max(worst, std::abs(grad[i] - expected_grad[i]) / std::max(std::abs(expected_grad[i]), 1.0));
    std::vector<double> emission(model.emission_len(), 0);
    model.add_emission(theta, model.mean_ploidy(), model.error_fraction(), emission.data());
    for (size_t i = 0; i < emission.size(); ++i)
        worst_emission = std::max(worst_emission, std::abs(emission[i] - expected_emission[i]) / std::max(std::abs(expected_emission[i]), 1.0));
    bool ok = std::abs(logp + 548.6940587900286) < 1e-9 * 548.7 && worst < 1e-7 && worst_emission < 1e-7;
    printf("ploidy: logp difference %.2e, worst gradient difference %.2e, worst emission difference %.2e: %s\n",
           logp + 548.6940587900286, worst, worst_emission, ok ? "ok" : "FAIL");
    return ok;
}
