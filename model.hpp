// The denoising model. logp is written with libtorch tensors and differentiated
// by its autograd; the sampler and caller need no gradients and are plain loops.
//
// GCNV_BLOCK=0 (default) builds one graph and lets libtorch use its threads;
// GCNV_BLOCK=n builds one graph per n intervals and runs them side by side.
#pragma once
#include <torch/torch.h>

#include <map>
#include <memory>
#include <random>

#include "infer.hpp"
#include "io.hpp"

constexpr double ARD_UPPER = 1e10;
constexpr size_t BLOCK = 256;

enum class Expectation { Map, Exact, Hybrid, Marginalize };

struct Config {
    size_t bias_factors, gc_bins;
    double mapping_error_rate, psi_t_scale, psi_s_scale, depth_correction_tau, log_mean_bias_std,
        init_ard_rel_unexplained_variance, gc_curve_sd;
};
struct CallingConfig {
    double p_alt, p_active, cnv_coherence_length, class_coherence_length;
    size_t max_copy_number;
};
struct Position {
    uint32_t contig, start, end;
    double gc;
};

struct Layout {
    size_t t, s, d, g;
    size_t psi_t() const { return 0; }
    size_t bias_t() const { return t; }
    size_t w_tu() const { return 2 * t; }
    size_t ard_u() const { return w_tu() + t * d; }
    size_t depth_s() const { return ard_u() + d; }
    size_t psi_s() const { return depth_s() + s; }
    size_t z_su() const { return psi_s() + s; }
    size_t z_sg() const { return z_su() + s * d; }
    size_t len() const { return z_sg() + s * g; }
};

struct Samples {
    std::vector<double> depth, exp_psi, z, z_gc;
};

// values[0] is the variable at offset depth_s().
inline Samples make_samples(const Layout& l, const double* values) {
    size_t first = l.depth_s();
    Samples out;
    for (size_t s = 0; s < l.s; ++s) out.depth.push_back(std::exp(values[l.depth_s() - first + s]));
    for (size_t s = 0; s < l.s; ++s) out.exp_psi.push_back(std::exp(std::exp(values[l.psi_s() - first + s])));
    out.z.assign(values + l.z_su() - first, values + l.z_su() - first + l.s * l.d);
    out.z_gc.assign(values + l.z_sg() - first, values + l.z_sg() - first + l.s * l.g);
    return out;
}

struct Model {
    Layout layout;
    Config config;
    CallingConfig calling;
    Expectation mode = Expectation::Hybrid;
    std::vector<Position> positions;
    std::vector<double> n, ln_factorial;  // [s * T + t]
    std::vector<size_t> gc_bin;
    std::vector<double> global_depth, average_ploidy;
    std::vector<size_t> baseline, contig_of;  // baseline is [s * J + j]
    size_t contigs = 0;
    std::vector<double> log_q_c, q_c, log_emission;  // [s][c][t]
    std::vector<double> q_entropy, c_map;            // [s][t]
    std::vector<double> log_q_tau;                   // [t * 2 + k]
    std::vector<char> active;
    std::vector<std::pair<size_t, size_t>> neighbours;
    bool update_classes = true;
    size_t emission_samples = 50;
    double internal_admixing = 0.75, external_admixing = 1.0;
    std::vector<double> snapshot_q_c, snapshot_q_tau;
    std::mt19937_64 rng;

    size_t states() const { return calling.max_copy_number + 1; }
    size_t emission_len() const { return log_emission.size(); }
    size_t baseline_of(size_t s, size_t t) const { return baseline[s * contigs + contig_of[t]]; }

    Model(Config config_, CallingConfig calling_, std::vector<Position> positions_, std::vector<double> counts,
          std::vector<double> depth, std::vector<double> ploidy, const std::vector<std::vector<size_t>>& baseline_,
          std::vector<size_t> contig_of_, uint32_t padding, uint64_t seed)
        : config(config_), calling(calling_), positions(std::move(positions_)), n(std::move(counts)),
          global_depth(std::move(depth)), average_ploidy(std::move(ploidy)), contig_of(std::move(contig_of_)), rng(seed) {
        size_t t_n = positions.size(), s_n = global_depth.size(), c_n = states();
        layout = {t_n, s_n, config.bias_factors, config.gc_bins};
        contigs = baseline_[0].size();
        for (auto& row : baseline_) baseline.insert(baseline.end(), row.begin(), row.end());
        for (auto& p : positions)
            gc_bin.push_back(std::min(size_t(p.gc * config.gc_bins), config.gc_bins ? config.gc_bins - 1 : 0));
        ln_factorial.resize(n.size());
        parallel_for(n.size(), [&](size_t i) { ln_factorial[i] = std::lgamma(n[i] + 1); });
        auto overlaps = [&](const Position& a, const Position& b) {
            return a.contig == b.contig &&
                   std::min<int64_t>(b.end, int64_t(a.end) + padding) - std::max<int64_t>(b.start, int64_t(a.start) - padding) > 0;
        };
        neighbours.resize(t_n);
        for (size_t t = 0; t < t_n; ++t) {
            size_t lo = t, hi = t;
            while (hi + 1 < t_n && overlaps(positions[t], positions[hi + 1])) ++hi;
            while (lo > 0 && overlaps(positions[t], positions[lo - 1])) --lo;
            neighbours[t] = {lo, hi};
        }
        log_q_c.resize(s_n * c_n * t_n);
        q_c = log_emission = std::vector<double>(s_n * c_n * t_n, 0);
        q_entropy = c_map = std::vector<double>(s_n * t_n, 0);
        active.assign(t_n, 0);
        for (size_t t = 0; t < t_n; ++t) {
            log_q_tau.push_back(std::log(1 - calling.p_active));
            log_q_tau.push_back(std::log(calling.p_active));
        }
        for (size_t s = 0; s < s_n; ++s)
            for (size_t t = 0; t < t_n; ++t)
                for (size_t c = 0; c < c_n; ++c) {
                    double silent = c == baseline_of(s, t) ? 1 - (c_n - 1) * calling.p_alt : calling.p_alt;
                    log_q_c[(s * c_n + c) * t_n + t] = std::log(silent * (1 - calling.p_active) + calling.p_active / c_n);
                }
        update_auxiliary();
    }

    void refresh_q_c() {
        uploaded.clear();  // the gradient uses the posteriors
        parallel_for(layout.s, [&](size_t s) {
            size_t size = states() * layout.t;
            for (size_t i = s * size; i < (s + 1) * size; ++i) q_c[i] = log_q_c[i] > -700 ? vmath::exp(log_q_c[i]) : 0;
        });
    }

    void update_auxiliary() {
        size_t t_n = layout.t, c_n = states();
        refresh_q_c();
        parallel_for(layout.s, [&](size_t s) {
            for (size_t t = 0; t < t_n; ++t) {
                double best = -INFINITY, h = 0;
                size_t at = 0;
                for (size_t c = 0; c < c_n; ++c) {
                    double l = log_q_c[(s * c_n + c) * t_n + t];
                    if (l > best) best = l, at = c;
                    if (l > -700) h -= vmath::exp(l) * l;
                }
                c_map[s * t_n + t] = double(at);
                q_entropy[s * t_n + t] = h;
            }
        });
        std::vector<size_t> before(t_n + 1, 0);
        for (size_t t = 0; t < t_n; ++t) before[t + 1] = before[t] + (log_q_tau[2 * t] < -std::log(2.0));
        for (size_t t = 0; t < t_n; ++t) active[t] = before[neighbours[t].second + 1] > before[neighbours[t].first];
    }

    size_t active_intervals() const { return std::count(active.begin(), active.end(), 1); }

    MeanField initial_approximation() const {
        const Layout& l = layout;
        MeanField a{std::vector<double>(l.len(), 0), std::vector<double>(l.len(), 0)};
        std::fill_n(a.mu.begin() + l.psi_t(), l.t, std::log(config.psi_t_scale));
        double ard = config.psi_t_scale * config.init_ard_rel_unexplained_variance;
        std::fill_n(a.mu.begin() + l.ard_u(), l.d, std::log(ard / (ARD_UPPER - ard)));
        for (size_t s = 0; s < l.s; ++s) {
            a.mu[l.depth_s() + s] = std::log(global_depth[s]);
            a.mu[l.psi_s() + s] = std::log(config.psi_s_scale);
        }
        return a;
    }

    // ---- logp and gradient -------------------------------------------------

    struct SampleVars {
        torch::Tensor depth, psi, z, z_gc, ard;
        std::vector<torch::Tensor*> leaves() { return {&depth, &psi, &z, &z_gc, &ard}; }
    };

    // The gradient step runs on the GPU with GCNV_DEVICE=cuda; everything else stays on the CPU.
    static torch::Device device() {
        const char* env = std::getenv("GCNV_DEVICE");
        return torch::Device(env && std::string(env) == "cuda" ? torch::kCUDA : torch::kCPU);
    }

    static torch::Tensor leaf(const double* values, int64_t rows, int64_t cols) {
        return torch::from_blob(const_cast<double*>(values), {rows, cols}, torch::kFloat64).to(device(), false, true).set_requires_grad(true);
    }
    static torch::Tensor tensor(std::vector<double> values, int64_t rows, int64_t cols) {
        return torch::from_blob(values.data(), {rows, cols}, torch::kFloat64).to(device(), false, true);
    }

    SampleVars sample_vars(const double* theta) const {
        const Layout& l = layout;
        return {leaf(theta + l.depth_s(), l.s, 1), leaf(theta + l.psi_s(), l.s, 1), leaf(theta + l.z_su(), l.s, l.d),
                leaf(theta + l.z_sg(), l.s, l.g), leaf(theta + l.ard_u(), 1, l.d)};
    }

    struct Part {
        double logp = 0;
        std::vector<std::vector<double>> sample, interval;
    };

    static std::vector<double> gradient_of(const torch::Tensor& v) {
        std::vector<double> out(v.numel(), 0);
        if (v.grad().defined()) {
            torch::Tensor g = v.grad().cpu().contiguous();
            std::copy_n(g.data_ptr<double>(), out.size(), out.begin());
        }
        return out;
    }

    static torch::Tensor precision(const torch::Tensor& ard) { return ARD_UPPER * torch::sigmoid(ard); }

    Part differentiate(torch::Tensor logp, SampleVars& v, std::vector<torch::Tensor> interval) const {
        logp.backward();
        Part part;
        part.logp = logp.item<double>();
        for (auto* leaf_ : v.leaves()) part.sample.push_back(gradient_of(*leaf_));
        for (auto& t : interval) part.interval.push_back(gradient_of(t));
        return part;
    }

    Part sample_priors(const double* theta) const {
        SampleVars v = sample_vars(theta);
        return differentiate(prior_logp(v), v, {});
    }

    torch::Tensor prior_logp(const SampleVars& v) const {
        const Layout& l = layout;
        double tau = config.depth_correction_tau, rate = 1 / config.psi_s_scale, sd = config.gc_curve_sd;
        std::vector<double> centre;
        for (double d : global_depth) centre.push_back(std::log(d) - 0.5 / tau);
        auto total = (-0.5 * tau * (v.depth - tensor(centre, l.s, 1)).square() + (0.5 * std::log(tau) - HALF_LN_2PI)).sum();
        total = total + (-rate * v.psi.exp() + v.psi + std::log(rate)).sum();
        if (l.d > 0) {
            total = total + (-0.5 * v.z.square() - HALF_LN_2PI).sum();
            total = total + (-torch::softplus(-v.ard) - torch::softplus(v.ard)).sum();
            total = total + double(l.t) * (0.5 * precision(v.ard).log() - HALF_LN_2PI).sum();
        }
        if (l.g > 0) total = total + (-0.5 * (v.z_gc / sd).square() - std::log(sd) - HALF_LN_2PI).sum();
        return total;
    }

    // The data of one group of intervals that need the same treatment, on the device.
    struct Cells {
        bool exact;
        torch::Tensor pick, counts, ln_factorial, c_map, weights, entropy;
    };
    struct BlockData {
        std::vector<Cells> cells;
        torch::Tensor gc_one_hot;
    };

    // On the GPU the data of each block is uploaded once and kept until the posteriors or the mode change.
    mutable std::map<size_t, BlockData> uploaded;
    mutable Expectation uploaded_mode = Expectation::Hybrid;

    BlockData block_data(size_t start, size_t len) const {
        const Layout& l = layout;
        int64_t s_n = l.s, c_n = states(), width = len;
        BlockData data;
        if (l.g > 0) {
            std::vector<double> one_hot(l.g * len, 0);
            for (size_t i = 0; i < len; ++i) one_hot[gc_bin[start + i] * len + i] = 1;
            data.gc_one_hot = tensor(one_hot, l.g, width);
        }

        // Intervals that use a single copy number, and those that need all of them.
        std::vector<int64_t> single, all;
        for (size_t i = 0; i < len; ++i) {
            bool exact = mode == Expectation::Exact || mode == Expectation::Marginalize ||
                         (mode == Expectation::Hybrid && active[start + i]);
            (exact ? all : single).push_back(i);
        }

        for (int exact = 0; exact < 2; ++exact) {
            std::vector<int64_t>& index = exact ? all : single;
            int64_t m = index.size();
            if (m == 0) continue;
            auto gather = [&](const std::vector<double>& values) {
                std::vector<double> out;
                out.reserve(s_n * m);
                for (int64_t s = 0; s < s_n; ++s)
                    for (int64_t i : index) out.push_back(values[s * l.t + start + i]);
                return tensor(out, s_n, m);
            };
            auto posterior = [&](const std::vector<double>& values) {
                std::vector<double> out;
                out.reserve(c_n * s_n * m);
                for (int64_t k = 0; k < c_n; ++k)
                    for (int64_t s = 0; s < s_n; ++s)
                        for (int64_t i : index) out.push_back(values[(s * c_n + k) * l.t + start + i]);
                return torch::from_blob(out.data(), {c_n, s_n, m}, torch::kFloat64).to(device(), false, true);
            };
            Cells cells;
            cells.exact = exact;
            cells.pick = torch::from_blob(index.data(), {m}, torch::kInt64).to(device(), false, true);
            cells.counts = gather(n);
            cells.ln_factorial = gather(ln_factorial);
            if (!exact) {
                cells.c_map = gather(c_map);
            } else if (mode == Expectation::Marginalize) {
                cells.weights = posterior(log_q_c);
            } else {
                cells.weights = posterior(q_c);
                cells.entropy = gather(q_entropy);
            }
            data.cells.push_back(std::move(cells));
        }
        return data;
    }

    // Log joint of the intervals [start, start + len), from the variables as tensors on the device.
    torch::Tensor block_logp(const SampleVars& v, const torch::Tensor& psi_log, const torch::Tensor& bias_t,
                             const torch::Tensor& w, const BlockData& data) const {
        const Layout& l = layout;
        int64_t s_n = l.s, c_n = states(), width = psi_log.size(1);

        auto psi_t = psi_log.exp();
        auto log_bias = bias_t.expand({s_n, width});
        if (l.d > 0) log_bias = log_bias + v.z.matmul(w.t());
        if (l.g > 0) log_bias = log_bias + v.z_gc.matmul(data.gc_one_hot);
        auto bias = log_bias.exp();
        auto alpha = (psi_t + v.psi.exp()).exp().sub(1).reciprocal().clamp_min(EPS);
        auto depth = v.depth.exp();
        auto scale = depth * (1 - config.mapping_error_rate);
        auto error = depth * config.mapping_error_rate * tensor(average_ploidy, s_n, 1);

        auto total = torch::zeros({}, torch::kFloat64).to(device());
        for (const Cells& cells : data.cells) {
            const torch::Tensor& counts = cells.counts;
            auto a = alpha.index_select(1, cells.pick);
            auto mean = bias.index_select(1, cells.pick) * scale;
            auto n_alpha = counts + a;
            auto constant = torch::lgamma(n_alpha) - cells.ln_factorial - torch::lgamma(a) + a * a.log();
            // Negative binomial log probability given the expected count mu.
            auto log_prob = [&](const torch::Tensor& mu) { return constant + counts * mu.log() - n_alpha * (mu + a).log(); };
            torch::Tensor logp;
            if (!cells.exact) {
                logp = log_prob(mean * cells.c_map + error);
            } else {
                std::vector<torch::Tensor> table;
                for (int64_t k = 0; k < c_n; ++k) table.push_back(log_prob(mean * double(k) + error));
                auto stacked = torch::stack(table, 0);
                if (mode == Expectation::Marginalize)
                    logp = torch::logsumexp(stacked + cells.weights, 0);
                else
                    logp = (stacked * cells.weights).sum(0) + cells.entropy;
            }
            total = total + logp.sum();
        }

        // Priors of the interval level variables and of W.
        double rate = 1 / config.psi_t_scale, sd = config.log_mean_bias_std;
        total = total + (-rate * psi_t + psi_log + std::log(rate)).sum();
        total = total + (-0.5 * (bias_t / sd).square() - std::log(sd) - HALF_LN_2PI).sum();
        if (l.d > 0) total = total - 0.5 * (w.square() * precision(v.ard)).sum();
        return total;
    }

    // The CPU path: a block with its own leaves, so that blocks can run side by side.
    Part block(const double* theta, size_t start, size_t len) const {
        const Layout& l = layout;
        int64_t width = len;
        SampleVars v = sample_vars(theta);
        auto psi_log = leaf(theta + l.psi_t() + start, 1, width);
        auto bias_t = leaf(theta + l.bias_t() + start, 1, width);
        auto w = leaf(theta + l.w_tu() + start * l.d, width, l.d);
        return differentiate(block_logp(v, psi_log, bias_t, w, block_data(start, len)), v, {psi_log, bias_t, w});
    }

    size_t block_size() const {
        const char* env = std::getenv("GCNV_BLOCK");
        size_t size = env ? std::strtoul(env, nullptr, 10) : 0;
        return size == 0 ? layout.t : size;
    }

    bool on_gpu() const { return device().is_cuda(); }

    // logp and its gradient for a parameter vector that is already on the GPU; both stay there.
    std::pair<torch::Tensor, torch::Tensor> logp_grad_device(const torch::Tensor& theta) const {
        const Layout& l = layout;
        if (uploaded_mode != mode) uploaded.clear();
        uploaded_mode = mode;
        auto grad = torch::zeros_like(theta);
        auto total = torch::zeros({}, theta.options());

        // A leaf that shares the memory of one variable in theta, and the addition of its gradient to grad.
        std::vector<std::pair<torch::Tensor, int64_t>> leaves;
        auto part = [&](size_t offset, int64_t rows, int64_t cols) {
            auto t = theta.narrow(0, offset, rows * cols).reshape({rows, cols}).detach().set_requires_grad(true);
            leaves.emplace_back(t, int64_t(offset));
            return t;
        };
        auto sample_parts = [&] {
            return SampleVars{part(l.depth_s(), l.s, 1), part(l.psi_s(), l.s, 1), part(l.z_su(), l.s, l.d),
                              part(l.z_sg(), l.s, l.g), part(l.ard_u(), 1, l.d)};
        };
        auto accumulate = [&](const torch::Tensor& logp) {
            logp.backward();
            total += logp.detach();
            for (auto& [t, offset] : leaves)
                if (t.grad().defined()) grad.narrow(0, offset, t.numel()).add_(t.grad().reshape({-1}));
            leaves.clear();
        };

        size_t size = block_size();
        for (size_t start = 0; start < l.t; start += size) {
            size_t len = std::min(size, l.t - start);
            auto found = uploaded.find(start);
            if (found == uploaded.end()) found = uploaded.emplace(start, block_data(start, len)).first;
            SampleVars v = sample_parts();
            auto psi_log = part(l.psi_t() + start, 1, len);
            auto bias_t = part(l.bias_t() + start, 1, len);
            auto w = part(l.w_tu() + start * l.d, len, l.d);
            accumulate(block_logp(v, psi_log, bias_t, w, found->second));
        }
        SampleVars v = sample_parts();
        accumulate(prior_logp(v));
        return {total, grad};
    }

    double logp_grad(const std::vector<double>& theta, std::vector<double>& grad) const {
        const Layout& l = layout;
        if (on_gpu()) {
            auto x = torch::from_blob(const_cast<double*>(theta.data()), {int64_t(theta.size())}, torch::kFloat64).to(device());
            auto [logp, g] = logp_grad_device(x);
            auto host = g.cpu();
            std::copy_n(host.data_ptr<double>(), grad.size(), grad.begin());
            return logp.item<double>();
        }
        size_t size = block_size();
        std::vector<Part> parts((l.t + size - 1) / size);
        auto run = [&](size_t b) { parts[b] = block(theta.data(), b * size, std::min(size, l.t - b * size)); };
        if (parts.size() == 1) {
            run(0);
        } else {
            torch::set_num_threads(1);
            parallel_for(parts.size(), run);
        }
        parts.push_back(sample_priors(theta.data()));
        torch::set_num_threads(THREADS);

        std::fill(grad.begin(), grad.end(), 0);
        double logp = 0;
        const size_t offsets[5] = {l.depth_s(), l.psi_s(), l.z_su(), l.z_sg(), l.ard_u()};
        for (auto& p : parts) {
            logp += p.logp;
            for (size_t i = 0; i < 5; ++i)
                for (size_t k = 0; k < p.sample[i].size(); ++k) grad[offsets[i] + k] += p.sample[i][k];
        }
        for (size_t b = 0; b + 1 < parts.size(); ++b) {
            size_t start = b * size;
            const size_t at[3] = {l.psi_t() + start, l.bias_t() + start, l.w_tu() + start * l.d};
            for (size_t i = 0; i < 3; ++i) std::copy(parts[b].interval[i].begin(), parts[b].interval[i].end(), grad.begin() + at[i]);
        }
        return logp;
    }

    // ---- sampling ------------------------------------------------------------

    struct Draw {
        std::vector<double> exp_psi_t, bias_t, w;
    };

    Draw draw_block(const MeanField& a, size_t start, size_t len, std::mt19937_64& random) const {
        const Layout& l = layout;
        std::normal_distribution<double> normal;
        auto value = [&](size_t i) { return a.mu[i] + a.std_of(i) * normal(random); };
        Draw d{std::vector<double>(len), std::vector<double>(len), std::vector<double>(len * l.d)};
        for (size_t i = 0; i < len; ++i) d.exp_psi_t[i] = std::exp(std::exp(value(l.psi_t() + start + i)));
        for (size_t i = 0; i < len; ++i) d.bias_t[i] = value(l.bias_t() + start + i);
        for (size_t i = 0; i < len * l.d; ++i) d.w[i] = value(l.w_tu() + start * l.d + i);
        return d;
    }

    // NumPy noise (the default). GATK has one stream for the calling draws and one for the copy ratios, the third and fourth
    // values of its RandomState, and each posterior sample takes one pass over all parameters in GATK's order.
    std::unique_ptr<numpy::Pcg64> emission_rng, ratio_rng;

    void use_numpy_samples(uint32_t seed) {
        emission_rng = std::make_unique<numpy::Pcg64>(numpy::function_seed(seed, 2), 0);
        ratio_rng = std::make_unique<numpy::Pcg64>(numpy::function_seed(seed, 3), 0);
    }

    // GATK lays the parameters out as psi_t, psi_s, bias, depth, ard, W, z, z_gc; entry k is GATK's k-th one here.
    std::vector<size_t> gatk_order() const {
        const Layout& l = layout;
        std::vector<size_t> order;
        auto add = [&](size_t start, size_t size) { for (size_t i = start; i < start + size; ++i) order.push_back(i); };
        add(l.psi_t(), l.t);
        add(l.psi_s(), l.s);
        add(l.bias_t(), l.t);
        add(l.depth_s(), l.s);
        add(l.ard_u(), l.d);
        add(l.w_tu(), l.t * l.d);
        add(l.z_su(), l.s * l.d + l.s * l.g);
        return order;
    }

    std::vector<double> numpy_sample(const MeanField& a, numpy::Pcg64& random) const {
        std::vector<double> theta(layout.len());
        for (size_t i : gatk_order()) theta[i] = a.mu[i] + a.std_of(i) * random.standard_normal();
        return theta;
    }

    Draw block_of(const std::vector<double>& theta, size_t start, size_t len) const {
        const Layout& l = layout;
        Draw d{std::vector<double>(len), std::vector<double>(len), std::vector<double>(len * l.d)};
        for (size_t i = 0; i < len; ++i) d.exp_psi_t[i] = std::exp(std::exp(theta[l.psi_t() + start + i]));
        for (size_t i = 0; i < len; ++i) d.bias_t[i] = theta[l.bias_t() + start + i];
        for (size_t i = 0; i < len * l.d; ++i) d.w[i] = theta[l.w_tu() + start * l.d + i];
        return d;
    }

    std::vector<Samples> draw_samples(const MeanField& a, size_t draws) {
        std::normal_distribution<double> normal;
        std::vector<Samples> out;
        for (size_t k = 0; k < draws; ++k) {
            std::vector<double> values;
            for (size_t i = layout.depth_s(); i < layout.len(); ++i) values.push_back(a.mu[i] + a.std_of(i) * normal(rng));
            out.push_back(make_samples(layout, values.data()));
        }
        return out;
    }

    // Bias and alpha of sample s for the intervals [start, start + len).
    void gather_cells(size_t s, size_t start, size_t len, const Samples& sample, const Draw& d, double* bias, double* alpha) const {
        const Layout& l = layout;
        for (size_t i = 0; i < len; ++i) {
            double log_bias = d.bias_t[i];
            for (size_t u = 0; u < l.d; ++u) log_bias += d.w[i * l.d + u] * sample.z[s * l.d + u];
            if (l.g > 0) log_bias += sample.z_gc[s * l.g + gc_bin[start + i]];
            bias[i] = log_bias;
            alpha[i] = d.exp_psi_t[i] * sample.exp_psi[s];
        }
        for (size_t i = 0; i < len; ++i) {
            bias[i] = vmath::exp(bias[i]);
            alpha[i] = std::max(1.0 / (alpha[i] - 1.0), EPS);
        }
    }

    // Adds one posterior sample to the log emission sums of the intervals [start, start + len).
    void add_emission(const Samples& sample, const Draw& d, size_t start, size_t len, std::vector<double>& out) const {
        const Layout& l = layout;
        size_t c_n = states();
        double bias[BLOCK], alpha[BLOCK], constant[BLOCK];
        for (size_t s = 0; s < l.s; ++s) {
            gather_cells(s, start, len, sample, d, bias, alpha);
            const double* counts = &n[s * l.t + start];
            const double* lf = &ln_factorial[s * l.t + start];
            for (size_t i = 0; i < len; ++i)
                constant[i] = vmath::lgamma(counts[i] + alpha[i]) - lf[i] - vmath::lgamma(alpha[i]) + alpha[i] * vmath::ln(alpha[i]);
            double eps = config.mapping_error_rate, scale = (1 - eps) * sample.depth[s],
                   error = eps * sample.depth[s] * average_ploidy[s];
            for (size_t c = 0; c < c_n; ++c) {
                double* sum = &out[(s * c_n + c) * l.t + start];
                for (size_t i = 0; i < len; ++i) {
                    double mu = scale * bias[i] * double(c) + error;
                    sum[i] += constant[i] + counts[i] * vmath::ln(mu) - (counts[i] + alpha[i]) * vmath::ln(mu + alpha[i]);
                }
            }
        }
    }

    std::vector<double> sample_emission(const MeanField& a) {
        const Layout& l = layout;
        size_t draws = emission_samples, blocks = (l.t + BLOCK - 1) / BLOCK;
        std::vector<double> out(l.s * states() * l.t, 0);
        if (emission_rng) {
            for (size_t k = 0; k < draws; ++k) {
                auto theta = numpy_sample(a, *emission_rng);
                auto sample = make_samples(l, theta.data() + l.depth_s());
                parallel_for(blocks, [&](size_t b) {
                    size_t start = b * BLOCK, len = std::min(BLOCK, l.t - start);
                    add_emission(sample, block_of(theta, start, len), start, len, out);
                });
            }
        } else {
            uint64_t seed = rng();
            auto samples = draw_samples(a, draws);
            parallel_for(blocks, [&](size_t b) {
                size_t start = b * BLOCK, len = std::min(BLOCK, l.t - start);
                std::seed_seq seq{seed, uint64_t(b)};
                std::mt19937_64 random(seq);
                for (auto& sample : samples) add_emission(sample, draw_block(a, start, len, random), start, len, out);
            });
        }
        for (double& v : out) v /= double(draws);
        return out;
    }

    // Adds the k-th posterior sample to the running mean and squared deviations of [start, start + len).
    void add_ratios(const Samples& sample, const Draw& d, size_t k, size_t start, size_t len, std::vector<double>& mean,
                    std::vector<double>& squares) const {
        const Layout& l = layout;
        double bias[BLOCK], alpha[BLOCK];
        for (size_t s = 0; s < l.s; ++s) {
            gather_cells(s, start, len, sample, d, bias, alpha);
            for (size_t i = 0; i < len; ++i) {
                size_t at = s * l.t + start + i;
                double ratio = n[at] / (sample.depth[s] * bias[i]), delta = ratio - mean[at];
                mean[at] += delta / double(k + 1);
                squares[at] += delta * (ratio - mean[at]);
            }
        }
    }

    // Mean and standard deviation of the denoised copy ratios, [s * T + t].
    std::pair<std::vector<double>, std::vector<double>> copy_ratios(const MeanField& a, size_t draws) {
        const Layout& l = layout;
        size_t blocks = (l.t + BLOCK - 1) / BLOCK;
        std::vector<double> mean(l.s * l.t, 0), squares(l.s * l.t, 0);
        if (ratio_rng) {
            for (size_t k = 0; k < draws; ++k) {
                auto theta = numpy_sample(a, *ratio_rng);
                auto sample = make_samples(l, theta.data() + l.depth_s());
                parallel_for(blocks, [&](size_t b) {
                    size_t start = b * BLOCK, len = std::min(BLOCK, l.t - start);
                    add_ratios(sample, block_of(theta, start, len), k, start, len, mean, squares);
                });
            }
        } else {
            uint64_t seed = rng();
            auto samples = draw_samples(a, draws);
            parallel_for(blocks, [&](size_t b) {
                size_t start = b * BLOCK, len = std::min(BLOCK, l.t - start);
                std::seed_seq seq{seed, uint64_t(b)};
                std::mt19937_64 random(seq);
                for (size_t k = 0; k < samples.size(); ++k)
                    add_ratios(samples[k], draw_block(a, start, len, random), k, start, len, mean, squares);
            });
        }
        for (double& v : squares) v = std::sqrt(v / double(draws - 1));  // sample variance, as GATK
        return {mean, squares};
    }

    // ---- calling -------------------------------------------------------------

    using Prior = std::array<std::array<double, MAX_STATES>, 2>;

    // ln pi of the silent and active class for one baseline copy number.
    Prior log_copy_prior(size_t base) const {
        Prior out{};
        for (size_t c = 0; c < states(); ++c) {
            out[0][c] = std::log(c == base ? 1 - (states() - 1) * calling.p_alt : calling.p_alt);
            out[1][c] = std::log(1.0 / states());
        }
        return out;
    }

    std::vector<double> stay_probabilities(double length) const {
        std::vector<double> out;
        for (size_t t = 0; t + 1 < positions.size(); ++t) {
            const Position &a = positions[t], &b = positions[t + 1];
            double distance = std::abs(0.5 * (double(b.start) + b.end) - 0.5 * (double(a.start) + a.end));
            out.push_back(a.contig != b.contig ? 0 : std::exp(-distance / length));
        }
        return out;
    }

    double update_copy_numbers(double temperature) {
        size_t t_n = layout.t, c_n = states();
        auto stay = stay_probabilities(calling.cnv_coherence_length);
        std::vector<double> sizes(layout.s);
        parallel_for(layout.s, [&](size_t s) {
            std::vector<Prior> priors;
            for (size_t j = 0; j < contigs; ++j) priors.push_back(log_copy_prior(baseline[s * contigs + j]));
            double log_prior[MAX_STATES];
            const Prior& first = priors[contig_of[0]];
            for (size_t c = 0; c < c_n; ++c)
                log_prior[c] = first[0][c] * std::exp(log_q_tau[0]) + first[1][c] * std::exp(log_q_tau[1]);
            thermalize(log_prior, c_n, 1.0);
            thermalize(log_prior, c_n, temperature);
            std::vector<double> log_trans((t_n - 1) * c_n * c_n);
            for (size_t t = 0; t + 1 < t_n; ++t) {
                const Prior& prior = priors[contig_of[t + 1]];
                double cls[2] = {std::exp(log_q_tau[2 * t + 2]), std::exp(log_q_tau[2 * t + 3])};
                double off[MAX_STATES] = {0}, diagonal[MAX_STATES] = {0};
                for (size_t c = 0; c < c_n; ++c)
                    for (size_t k = 0; k < 2; ++k)
                        if (cls[k] > 0) {
                            double moved = (1 - stay[t]) * std::exp(prior[k][c]);
                            off[c] += cls[k] * std::log(moved);
                            diagonal[c] += cls[k] * std::log(moved + stay[t]);
                        }
                for (size_t a = 0; a < c_n; ++a) {
                    double* row = &log_trans[t * c_n * c_n + a * c_n];
                    std::copy(off, off + c_n, row);
                    row[a] = diagonal[a];
                    thermalize(row, c_n, 1.0);
                    thermalize(row, c_n, temperature);
                }
            }
            std::vector<double> emission(t_n * c_n), old(t_n * c_n), fresh(t_n * c_n);
            for (size_t t = 0; t < t_n; ++t)
                for (size_t c = 0; c < c_n; ++c) {
                    emission[t * c_n + c] = log_emission[(s * c_n + c) * t_n + t];
                    old[t * c_n + c] = log_q_c[(s * c_n + c) * t_n + t];
                }
            forward_backward(c_n, t_n, log_prior, log_trans.data(), emission.data(), temperature, fresh.data());
            sizes[s] = admix(old.data(), fresh.data(), c_n, t_n, internal_admixing);
            for (size_t t = 0; t < t_n; ++t)
                for (size_t c = 0; c < c_n; ++c) log_q_c[(s * c_n + c) * t_n + t] = old[t * c_n + c];
        });
        double total = 0;
        for (double v : sizes) total += v;
        return total / layout.s;
    }

    std::vector<double> class_emission() const {
        size_t t_n = layout.t, c_n = states();
        auto stay = stay_probabilities(calling.cnv_coherence_length);
        std::vector<Prior> priors;
        for (size_t b = 0; b <= *std::max_element(baseline.begin(), baseline.end()); ++b) priors.push_back(log_copy_prior(b));
        std::vector<double> out(2 * t_n, 0);
        parallel_for(t_n, [&](size_t t) {
            double tables[MAX_STATES][4][MAX_STATES];
            bool ready[MAX_STATES] = {false};
            double* row = &out[2 * t];
            for (size_t s = 0; s < layout.s; ++s) {
                size_t base = baseline_of(s, t);
                auto posterior = [&](size_t c, size_t at) { return q_c[(s * c_n + c) * t_n + at]; };
                if (t == 0) {
                    for (size_t k = 0; k < 2; ++k)
                        for (size_t c = 0; c < c_n; ++c)
                            if (posterior(c, 0) > 0) row[k] += priors[base][k][c] * posterior(c, 0);
                    continue;
                }
                if (!ready[base]) {
                    for (size_t k = 0; k < 2; ++k)
                        for (size_t c = 0; c < c_n; ++c) {
                            double moved = (1 - stay[t - 1]) * std::exp(priors[base][k][c]);
                            tables[base][2 * k][c] = std::log(moved);
                            tables[base][2 * k + 1][c] = std::log(moved + stay[t - 1]);
                        }
                    ready[base] = true;
                }
                double before = 0;
                for (size_t c = 0; c < c_n; ++c) before += posterior(c, t - 1);
                for (size_t k = 0; k < 2; ++k)
                    for (size_t c = 0; c < c_n; ++c) {
                        double now = posterior(c, t), same = posterior(c, t - 1);
                        if (now == 0) continue;
                        double value = before - same > 0 ? tables[base][2 * k][c] * (before - same) : 0;
                        if (same > 0) value += tables[base][2 * k + 1][c] * same;
                        row[k] += now * value;
                    }
            }
        });
        return out;
    }

    double update_interval_classes(double temperature) {
        size_t t_n = layout.t;
        auto emission = class_emission();
        double probabilities[2] = {1 - calling.p_active, calling.p_active};
        auto stay = stay_probabilities(calling.class_coherence_length);
        double log_prior[2] = {std::log(probabilities[0]), std::log(probabilities[1])};
        thermalize(log_prior, 2, temperature);
        std::vector<double> log_trans(4 * (t_n - 1)), fresh(2 * t_n);
        for (size_t t = 0; t + 1 < t_n; ++t)
            for (size_t a = 0; a < 2; ++a) {
                double* row = &log_trans[4 * t + 2 * a];
                for (size_t k = 0; k < 2; ++k) row[k] = std::log((1 - stay[t]) * probabilities[k] + (a == k ? stay[t] : 0));
                thermalize(row, 2, temperature);
            }
        forward_backward(2, t_n, log_prior, log_trans.data(), emission.data(), temperature, fresh.data());
        return admix(log_q_tau.data(), fresh.data(), 2, t_n, internal_admixing);
    }

    void begin_calling() {
        snapshot_q_c = log_q_c;
        snapshot_q_tau = log_q_tau;
    }

    double call(const std::vector<double>& emission, double temperature) {
        log_emission = emission;
        double update = update_copy_numbers(temperature);
        refresh_q_c();
        if (update_classes) update = std::max(update, update_interval_classes(temperature));
        return update;
    }

    void end_calling() {
        double floor = update_classes ? EPS : 0.0;
        double new_weight = std::log(std::max(external_admixing, floor)), old_weight = std::log(std::max(1 - external_admixing, floor));
        auto mix = [&](std::vector<double>& fresh, const std::vector<double>& old) {
            for (size_t i = 0; i < fresh.size(); ++i) fresh[i] = logaddexp(fresh[i] + new_weight, old[i] + old_weight);
        };
        mix(log_q_c, snapshot_q_c);
        if (update_classes) mix(log_q_tau, snapshot_q_tau);
        update_auxiliary();
        fprintf(stderr, "  CNV-active intervals: %zu of %zu\n", active_intervals(), layout.t);
    }
};
