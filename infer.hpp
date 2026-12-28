// The ADVI optimiser and the hybrid inference loop, shared by ploidy and the caller.
#pragma once
#include <torch/torch.h>

#include <chrono>
#include <deque>
#include <cstdlib>
#include <memory>
#include <limits>
#include <random>

#include "math.hpp"
#include "numpy_rng.hpp"

using Clock = std::chrono::steady_clock;
inline double seconds_since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

struct MeanField {
    std::vector<double> mu, rho;
    double std_of(size_t i) const { return softplus(rho[i]); }
};

// ---- ADVI ------------------------------------------------------------------

constexpr size_t NOISE_BLOCK = 1 << 14;

struct AdviDefaults {
    double learning_rate = 0.01, beta2 = 0.99, temperature = 1.5;
    size_t thermal_iters = 2500;
};

// Random numbers as GATK draws them (the default), unless GCNV_RNG=native asks for the C++ generators.
inline bool numpy_noise_wanted() {
    const char* env = std::getenv("GCNV_RNG");
    std::string name = env ? env : "";
    ensure(name.empty() || name == "numpy" || name == "native", "GCNV_RNG must be numpy or native");
    return name != "native";
}

struct Advi {
    MeanField approx;
    double learning_rate, beta1, beta2, temperature, temperature_drop, correction;
    std::vector<char> active;  // empty updates everything
    std::vector<double> mu_m, mu_u, rho_m, rho_u, eps, theta, grad, grad_mu, grad_rho;
    std::vector<std::mt19937_64> rngs;
    // NumPy noise (the default): one serial stream as in GATK; gatk_order[k] is the parameter that gets its k-th value.
    std::unique_ptr<numpy::Pcg64> gatk_rng;
    std::vector<size_t> gatk_order;

    Advi(MeanField a, const Args& args, uint64_t seed, std::vector<char> active_, const AdviDefaults& d = {})
        : approx(std::move(a)), active(std::move(active_)) {
        learning_rate = args.real("learning-rate", d.learning_rate);
        beta1 = args.real("adamax-beta-1", 0.9);
        beta2 = args.real("adamax-beta-2", d.beta2);
        temperature = args.real("initial-temperature", d.temperature);
        temperature_drop = (temperature - 1) / std::max<size_t>(args.count("num-thermal-advi-iters", d.thermal_iters), 1);
        correction = beta1;
        size_t dim = approx.mu.size();
        mu_m = mu_u = rho_m = rho_u = eps = theta = grad = grad_mu = grad_rho = std::vector<double>(dim, 0);
        for (size_t b = 0; b * NOISE_BLOCK < dim; ++b) {
            std::seed_seq seq{seed, uint64_t(b), uint64_t(0xadf1)};
            rngs.emplace_back(seq);
        }
    }

    void use_numpy_noise(uint32_t seed, std::vector<size_t> order) {
        ensure(order.size() == approx.mu.size(), "the noise order does not cover every parameter");
        gatk_order = std::move(order);
        // Seed 0 of the RandomState goes to the initial point, the next one to the training step function.
        gatk_rng = std::make_unique<numpy::Pcg64>(numpy::function_seed(seed, 1), 0);
    }

    // On the GPU the parameters and Adamax moments stay there between steps; pull() brings them back to the vectors.
    bool on_device = false;
    torch::Tensor d_mu, d_rho, d_mu_m, d_mu_u, d_rho_m, d_rho_u, d_active;

    void push(torch::Device device) {
        auto up = [&](std::vector<double>& v) {
            return torch::from_blob(v.data(), {int64_t(v.size())}, torch::kFloat64).to(device, false, true);
        };
        d_mu = up(approx.mu), d_rho = up(approx.rho);
        d_mu_m = up(mu_m), d_mu_u = up(mu_u), d_rho_m = up(rho_m), d_rho_u = up(rho_u);
        d_active = torch::Tensor();
        if (!active.empty())
            d_active = torch::from_blob(active.data(), {int64_t(active.size())}, torch::kInt8).to(device).ne(0);
        on_device = true;
    }

    void pull() {
        if (!on_device) return;
        auto down = [](const torch::Tensor& t, std::vector<double>& v) {
            auto host = t.cpu();
            std::copy_n(host.data_ptr<double>(), v.size(), v.begin());
        };
        down(d_mu, approx.mu), down(d_rho, approx.rho);
        down(d_mu_m, mu_m), down(d_mu_u, mu_u), down(d_rho_m, rho_m), down(d_rho_u, rho_u);
        on_device = false;
    }

    // The same step as below, with everything but the noise on the GPU.
    template <class M>
    double step_device(M& model) {
        torch::NoGradGuard no_grad;
        if (!on_device) push(torch::Device(torch::kCUDA));
        if (gatk_rng)
            for (size_t i : gatk_order) eps[i] = gatk_rng->standard_normal();
        else
            parallel_for(rngs.size(), [&](size_t b) {
                std::normal_distribution<double> normal;
                for (size_t i = b * NOISE_BLOCK; i < std::min(eps.size(), (b + 1) * NOISE_BLOCK); ++i) eps[i] = normal(rngs[b]);
            });
        auto noise = torch::from_blob(eps.data(), {int64_t(eps.size())}, torch::kFloat64).to(d_mu.device());
        auto sigma = torch::softplus(d_rho);
        auto logq = (-0.5 * noise.square() - HALF_LN_2PI - sigma.log()).sum();
        torch::Tensor logp, grad_logp;
        {
            torch::AutoGradMode with_grad(true);
            std::tie(logp, grad_logp) = model.logp_grad_device(d_mu + sigma * noise);
        }
        double t = temperature;
        correction *= beta1;
        double a = learning_rate / (1 - correction);
        auto slope = torch::sigmoid(d_rho);
        auto update = [&](torch::Tensor& parameter, torch::Tensor& m, torch::Tensor& u, const torch::Tensor& g) {
            auto new_m = beta1 * m + (1 - beta1) * g;
            auto new_u = torch::maximum(beta2 * u, g.abs());
            auto next = parameter - a * new_m / (new_u + 1e-8);
            if (d_active.defined()) {
                new_m = torch::where(d_active, new_m, m);
                new_u = torch::where(d_active, new_u, u);
                next = torch::where(d_active, next, parameter);
            }
            m = new_m, u = new_u, parameter = next;
        };
        auto gr = -t * slope / sigma - grad_logp * noise * slope;
        update(d_mu, d_mu_m, d_mu_u, -grad_logp);
        update(d_rho, d_rho_m, d_rho_u, gr);
        temperature = std::max(t - temperature_drop, 1.0);
        return t * logq.template item<double>() - logp.template item<double>();
    }

    // One optimizer step; returns the noisy loss T * log q - log p.
    template <class M>
    double step(M& model) {
        if constexpr (requires { model.on_gpu(); })
            if (model.on_gpu()) return step_device(model);
        size_t dim = approx.mu.size();
        std::vector<double> logq(rngs.size(), 0);
        if (gatk_rng)
            for (size_t i : gatk_order) eps[i] = gatk_rng->standard_normal();
        parallel_for(rngs.size(), [&](size_t b) {
            std::normal_distribution<double> normal;
            for (size_t i = b * NOISE_BLOCK; i < std::min(dim, (b + 1) * NOISE_BLOCK); ++i) {
                if (!gatk_rng) eps[i] = normal(rngs[b]);
                double sigma = softplus(approx.rho[i]);
                theta[i] = approx.mu[i] + sigma * eps[i];
                logq[b] += -0.5 * eps[i] * eps[i] - HALF_LN_2PI - std::log(sigma);
            }
        });
        double total_logq = 0;
        for (double v : logq) total_logq += v;
        double logp = model.logp_grad(theta, grad);
        double t = temperature;
        correction *= beta1;
        double a = learning_rate / (1 - correction);
        parallel_for(rngs.size(), [&](size_t b) {
            for (size_t i = b * NOISE_BLOCK; i < std::min(dim, (b + 1) * NOISE_BLOCK); ++i) {
                double slope = 1 / (1 + std::exp(-approx.rho[i]));
                double gm = -grad[i];
                double gr = -t * slope / softplus(approx.rho[i]) - grad[i] * eps[i] * slope;
                if (!active.empty() && !active[i]) continue;
                mu_m[i] = beta1 * mu_m[i] + (1 - beta1) * gm;
                mu_u[i] = std::max(beta2 * mu_u[i], std::abs(gm));
                approx.mu[i] -= a * mu_m[i] / (mu_u[i] + 1e-8);
                rho_m[i] = beta1 * rho_m[i] + (1 - beta1) * gr;
                rho_u[i] = std::max(beta2 * rho_u[i], std::abs(gr));
                approx.rho[i] -= a * rho_m[i] / (rho_u[i] + 1e-8);
            }
        });
        temperature = std::max(t - temperature_drop, 1.0);
        return t * total_logq - logp;
    }
};

// Weighted linear regression over the last `window` losses.
struct Convergence {
    size_t window, countdown, observed = 0, under = 0;
    double threshold, snr = NAN, sw = 0, swx = 0, swxx = 0;
    std::deque<double> values;
    std::vector<double> weights;

    Convergence(size_t window, double threshold, size_t countdown) : window(window), countdown(countdown), threshold(threshold) {}

    bool add(double loss, size_t iteration) {
        ++observed;
        values.push_back(loss);
        if (values.size() > window) values.pop_front();
        if (observed < 2) return false;
        if (observed <= window) {
            double lambda = std::exp(-std::log(2.0) / observed);
            weights.clear();
            sw = swx = swxx = 0;
            for (size_t i = 1; i <= observed; ++i) {
                double w = std::pow(lambda, double(observed - i));
                weights.push_back(w);
                sw += w;
                swx += w * i;
                swxx += w * double(i) * i;
            }
        }
        double wy = 0, wxy = 0;
        for (size_t i = 0; i < values.size(); ++i) {
            wy += weights[i] * values[i];
            wxy += weights[i] * double(i + 1) * values[i];
        }
        double det = sw * swxx - swx * swx;
        double intercept = (swxx * wy - swx * wxy) / det, slope = (sw * wxy - swx * wy) / det, variance = 0;
        for (size_t i = 0; i < values.size(); ++i) {
            double dev = values[i] - intercept - slope * double(i + 1);
            variance += weights[i] * dev * dev;
        }
        snr = std::abs(slope) * window / std::sqrt(2 * std::abs(variance / sw));
        under = snr < threshold && iteration > window ? under + 1 : 0;
        return under >= countdown;
    }
};

// ---- hybrid loop -------------------------------------------------------------

struct Params {
    size_t max_iters_first, max_iters_next, min_epochs, max_epochs, sampling_rounds, calling_iters;
    double sampling_error, calling_threshold, snr_threshold;
    size_t snr_window, snr_countdown;
    bool discrete = true;
    std::string name;
};

inline double median(std::vector<double>& v) {
    size_t n = v.size();
    std::nth_element(v.begin(), v.begin() + n / 2, v.end());
    double high = v[n / 2];
    return n % 2 ? high : 0.5 * (high + *std::max_element(v.begin(), v.begin() + n / 2));
}

template <class M>
bool run(M& model, Advi& advi, const Params& p, double norm, std::vector<double>& history) {
    Convergence tracker(p.snr_window, p.snr_threshold, p.snr_countdown);
    std::vector<double> estimate(p.discrete ? model.emission_len() : 0, 0);
    size_t iteration = 1, epoch = 1;
    bool all_converged = false;
    while (epoch <= p.max_epochs) {
        auto premature = [&] { return epoch < p.min_epochs || std::abs(advi.temperature - 1) > 1e-6; };
        size_t max_iters = epoch > 1 ? p.max_iters_next : p.max_iters_first, steps = 0;
        bool continuous = false;
        double sum = 0;
        auto started = Clock::now();
        while (steps < max_iters) {
            double loss = advi.step(model) / norm;
            ensure(std::isfinite(loss), "the ELBO is not finite; inference diverged");
            sum += loss;
            ++steps;
            history.push_back(-loss);
            if (steps % 100 == 0)
                fprintf(stderr, "%sepoch %zu: iteration %zu, loss %.3f, SNR %.2f, T %.2f, %.0f ms per iteration\n", p.name.c_str(), epoch,
                        steps, loss, tracker.snr, advi.temperature, seconds_since(started) * 1000 / steps);
            if (tracker.add(loss, ++iteration)) {
                if (premature()) tracker.under = 0;
                else {
                    continuous = true;
                    break;
                }
            }
        }
        advi.pull();  // the sampler, the caller and the writers read the parameters from the vectors
        double advi_seconds = seconds_since(started);
        bool sampled = !p.discrete, called = !p.discrete;
        size_t rounds = 0;
        double error = NAN, update = NAN;
        while (rounds < p.sampling_rounds && !sampled) {
            auto draw = model.sample_emission(advi.approx);
            double weight = 1.0 / double(rounds + 1);
            std::vector<double> relative(estimate.size());
            for (size_t i = 0; i < estimate.size(); ++i) {
                double change = (draw[i] - estimate[i]) * weight;
                estimate[i] += change;
                double r = std::abs(change / estimate[i]);
                relative[i] = std::isnan(r) ? 0 : std::min(r, std::numeric_limits<double>::max());
            }
            error = median(relative);
            ++rounds;
            sampled = error < p.sampling_error;
        }
        if (p.discrete) {
            model.begin_calling();
            for (size_t i = 0; i < p.calling_iters && !called; ++i) {
                update = model.call(estimate, advi.temperature);
                called = update < p.calling_threshold;
            }
            model.end_calling();
        }
        fprintf(stderr, "%sepoch %zu: %zu iterations in %.1fs, mean loss %.3f, SNR %.2f, T %.2f, sampling rounds %zu (%.2e), call update %.2e, total %.1fs\n",
                p.name.c_str(), epoch, steps, advi_seconds, sum / std::max<size_t>(steps, 1), tracker.snr, advi.temperature, rounds, error,
                update, seconds_since(started));
        all_converged = continuous && sampled && called;
        ++epoch;
        if (all_converged && !premature()) break;
        tracker.under = 0;
    }
    return all_converged;
}

