// Vectorisable ln/exp/lgamma for the sampler, and forward-backward in log space.
#pragma once
#include <bit>
#include <cstdint>
#include <cmath>
#include <limits>

#include "util.hpp"

constexpr double EPS = 1e-10;
constexpr double HALF_LN_2PI = 0.9189385332046728;
constexpr size_t MAX_STATES = 16;

inline double softplus(double x) { return x > 0 ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x)); }

inline double logaddexp(double a, double b) {
    double d = b - a;
    if (std::isnan(d)) d = 0;
    return d >= 0 ? b + std::log1p(std::exp(-d)) : a + std::log1p(std::exp(d));
}

namespace vmath {
constexpr double LN2_HI = 6.93147180369123816490e-01, LN2_LO = 1.90821492927058770002e-10;
constexpr double ROUND = 6755399441055744.0, TWO52 = 4503599627370496.0;

inline double ln(double x) {
    uint64_t shifted = std::bit_cast<uint64_t>(x) + (0x3ff0000000000000ULL - 0x3fe6a09e00000000ULL);
    double k = std::bit_cast<double>((shifted >> 52) | std::bit_cast<uint64_t>(TWO52)) - TWO52 - 1023.0;
    double m = std::bit_cast<double>((shifted & 0x000fffffffffffffULL) + 0x3fe6a09e00000000ULL);
    double f = m - 1.0, s = f / (2.0 + f), z = s * s, w = z * z;
    double t1 = w * (3.999999999940941908e-01 + w * (2.222219843214978396e-01 + w * 1.531383769920937332e-01));
    double t2 = z * (6.666666666666735130e-01 + w * (2.857142874366239149e-01 + w * (1.818357216161805012e-01 + w * 1.479819860511658591e-01)));
    double hfsq = 0.5 * f * f;
    return k * LN2_HI - ((hfsq - (s * (hfsq + t1 + t2) + k * LN2_LO)) - f);
}

inline double exp(double x) {
    x = std::min(std::max(x, -708.0), 709.0);
    double shifted = x * 1.4426950408889634 + ROUND;
    double k = shifted - ROUND;
    double r = (x - k * LN2_HI) - k * LN2_LO;
    double p = 1.0 / 479001600.0;
    for (double c : {1.0 / 39916800.0, 1.0 / 3628800.0, 1.0 / 362880.0, 1.0 / 40320.0, 1.0 / 5040.0, 1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0})
        p = c + r * p;
    int64_t n = std::bit_cast<int64_t>(shifted) - std::bit_cast<int64_t>(ROUND);
    return p * std::bit_cast<double>(uint64_t(n + 1023) << 52);
}

inline double lgamma(double x) {
    double product = x * (x + 1) * (x + 2) * (x + 3) * ((x + 4) * (x + 5) * (x + 6) * (x + 7));
    double y = x + 8, i = 1 / y, i2 = i * i;
    double series = i * (1.0 / 12 - i2 * (1.0 / 360 - i2 * (1.0 / 1260 - i2 * (1.0 / 1680 - i2 * (1.0 / 1188)))));
    return (y - 0.5) * ln(y) - y + HALF_LN_2PI + series - ln(product);
}
}  // namespace vmath

inline double logsumexp(const double* x, size_t n) {
    double max = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < n; ++i) max = std::max(max, x[i]);
    if (std::isinf(max)) return max;
    double sum = 0;
    for (size_t i = 0; i < n; ++i) sum += vmath::exp(x[i] - max);
    return vmath::ln(sum) + max;
}

// Divides by the temperature and normalises.
inline void thermalize(double* row, size_t n, double temperature) {
    for (size_t i = 0; i < n; ++i) row[i] /= temperature;
    double total = logsumexp(row, n);
    for (size_t i = 0; i < n; ++i) row[i] -= total;
}

inline void shift(double* row, size_t n) {
    double max = *std::max_element(row, row + n);
    if (std::isfinite(max))
        for (size_t i = 0; i < n; ++i) row[i] -= max;
}

// log_trans is (steps - 1) * n * n; log_emission and posterior are steps * n.
inline void forward_backward(size_t n, size_t steps, const double* log_prior, const double* log_trans,
                             const double* log_emission, double temperature, double* posterior) {
    double inverse = 1.0 / temperature, terms[MAX_STATES], beta[MAX_STATES] = {0}, next[MAX_STATES], ahead[MAX_STATES];
    for (size_t c = 0; c < n; ++c) posterior[c] = log_prior[c] + inverse * log_emission[c];
    shift(posterior, n);
    for (size_t t = 1; t < steps; ++t) {
        const double* previous = posterior + (t - 1) * n;
        const double* trans = log_trans + (t - 1) * n * n;
        double* row = posterior + t * n;
        for (size_t b = 0; b < n; ++b) {
            for (size_t a = 0; a < n; ++a) terms[a] = previous[a] + trans[a * n + b];
            row[b] = inverse * log_emission[t * n + b] + logsumexp(terms, n);
        }
        shift(row, n);
    }
    for (size_t t = steps; t-- > 0;) {
        double* row = posterior + t * n;
        for (size_t c = 0; c < n; ++c) row[c] += beta[c];
        double total = logsumexp(row, n);
        for (size_t c = 0; c < n; ++c) row[c] -= total;
        if (t == 0) break;
        const double* trans = log_trans + (t - 1) * n * n;
        for (size_t b = 0; b < n; ++b) ahead[b] = beta[b] + inverse * log_emission[t * n + b];
        for (size_t a = 0; a < n; ++a) {
            for (size_t b = 0; b < n; ++b) terms[b] = ahead[b] + trans[a * n + b];
            next[a] = logsumexp(terms, n);
        }
        shift(next, n);
        std::copy(next, next + n, beta);
    }
}

// Mixes new into old; returns the Jensen-Shannon update size averaged over positions.
inline double admix(double* old, const double* fresh, size_t states, size_t steps, double rate) {
    double new_weight = std::log(rate), old_weight = std::log(1 - rate), total = 0, mixed[MAX_STATES];
    for (size_t t = 0; t < steps; ++t) {
        double* o = old + t * states;
        const double* f = fresh + t * states;
        double distance = 0;
        for (size_t c = 0; c < states; ++c) {
            mixed[c] = logaddexp(f[c] + new_weight, o[c] + old_weight);
            double log_difference = mixed[c] - o[c];
            if (std::isnan(log_difference)) log_difference = 0;
            double difference = vmath::exp(mixed[c]) - vmath::exp(o[c]);
            if (difference != 0) distance += difference * log_difference;
        }
        total += 0.5 * distance;
        std::copy(mixed, mixed + states, o);
    }
    return total / steps;
}
