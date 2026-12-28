// The random streams GATK's Python step uses for its training noise: RandomState (MT19937) draws one seed per
// compiled function, SeedSequence(seed).spawn() expands it into PCG64 generators, and NumPy's ziggurat turns the
// bits into normal deviates. The ziggurat tables come from NumPy's source (setup_deps.sh) and standard_normal()
// follows random_standard_normal() in numpy/random/src/distributions/distributions.c (BSD licence,
// third_party/numpy/LICENSE.txt).
// Matches NumPy 1.26.2 with PyMC 5.10.1, the versions GATK 4.7.0.0 pins.
#pragma once
#include <cmath>
#include <cstdint>
#include <random>

namespace numpy::tables {
#include "third_party/numpy/ziggurat_constants.h"
}

namespace numpy {

// The n-th value (counting from 0) of RandomState(seed).randint(2**30).
inline uint32_t function_seed(uint32_t seed, size_t n) {
    std::mt19937 twister(seed);
    twister.discard(n);
    return uint32_t(twister()) & 0x3fffffffu;
}

// PCG64(SeedSequence(seed).spawn(child + 1)[child]).
class Pcg64 {
    using u128 = unsigned __int128;
    u128 state = 0, increment = 0;

    uint64_t next() {
        step();
        uint64_t x = uint64_t(state >> 64) ^ uint64_t(state);
        unsigned rot = unsigned(state >> 122);
        return (x >> rot) | (x << ((64 - rot) & 63));
    }
    double uniform() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }
    void step() {
        const u128 multiplier = (u128(0x2360ed051fc65da4ULL) << 64) | 0x4385df649fccf645ULL;
        state = state * multiplier + increment;
    }

public:
    Pcg64(uint32_t seed, uint32_t child) {
        uint32_t pool[4], constant = 0x43b0d7e5u;
        auto hash = [&](uint32_t value) {
            value ^= constant;
            constant *= 0x931e8875u;
            value *= constant;
            return value ^ (value >> 16);
        };
        auto mix = [](uint32_t x, uint32_t y) {
            uint32_t r = 0xca01f9ddu * x - 0x4973f715u * y;
            return r ^ (r >> 16);
        };
        for (int i = 0; i < 4; ++i) pool[i] = hash(i == 0 ? seed : 0);
        for (int from = 0; from < 4; ++from)
            for (int to = 0; to < 4; ++to)
                if (from != to) pool[to] = mix(pool[to], hash(pool[from]));
        for (int to = 0; to < 4; ++to) pool[to] = mix(pool[to], hash(child));  // the spawn key

        uint32_t words[8], output = 0x8b51f9ddu;
        for (int i = 0; i < 8; ++i) {
            uint32_t value = pool[i % 4] ^ output;
            output *= 0x58f38dedu;
            value *= output;
            words[i] = value ^ (value >> 16);
        }
        auto word64 = [&](int i) { return uint64_t(words[2 * i]) | uint64_t(words[2 * i + 1]) << 32; };
        u128 initial = (u128(word64(0)) << 64) | word64(1), sequence = (u128(word64(2)) << 64) | word64(3);
        increment = (sequence << 1) | 1;
        step();
        state += initial;
        step();
    }

    // No fused multiply-add here: NumPy's build has none, and it would change which draws are accepted.
    __attribute__((optimize("fp-contract=off"))) double standard_normal() {
        using namespace tables;
        for (;;) {
            uint64_t r = next();
            int idx = r & 0xff;
            r >>= 8;
            int sign = r & 0x1;
            uint64_t rabs = (r >> 1) & 0x000fffffffffffffULL;
            double x = rabs * wi_double[idx];
            if (sign) x = -x;
            if (rabs < ki_double[idx]) return x;  // 99.3% of the draws
            if (idx == 0) {
                for (;;) {  // the tail
                    double xx = -ziggurat_nor_inv_r * std::log1p(-uniform());
                    double yy = -std::log1p(-uniform());
                    if (yy + yy > xx * xx) return ((rabs >> 8) & 0x1) ? -(ziggurat_nor_r + xx) : ziggurat_nor_r + xx;
                }
            }
            if ((fi_double[idx - 1] - fi_double[idx]) * uniform() + fi_double[idx] < std::exp(-0.5 * x * x)) return x;
        }
    }
};

}  // namespace numpy
