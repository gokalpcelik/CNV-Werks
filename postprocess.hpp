// PostprocessGermlineCNVCalls: per-sample VCFs of intervals and segments, and denoised copy ratios.
// Follows PostprocessGermlineCNVCalls.java and gcnvkernel's viterbi_segmentation.py and segment_quality_utils.py.
#pragma once
#include <cfloat>
#include <numeric>

#include "io.hpp"
#include "math.hpp"
#include "vcf.hpp"

namespace post {

// ---- phred arithmetic --------------------------------------------------------

constexpr double PHRED_PER_NAT = 4.342944819032518;  // 10 / ln 10

inline double log_complement(double logp) {  // log(1 - exp(logp))
    double capped = std::min(0.0, logp);
    return capped >= -0.6931471805599453 ? std::log(-std::expm1(capped)) : std::log1p(-std::exp(capped));
}

inline double phred(double logp) {
    return std::min(-PHRED_PER_NAT * std::min(0.0, logp), -PHRED_PER_NAT * std::log(DBL_MIN));
}

// log(1 - prod(1 - exp(a_i)))
inline double log_any(std::vector<double> a) {
    for (double& v : a) v = std::min(v, 0.0);
    std::sort(a.begin(), a.end(), std::greater<double>());
    double x = a[0];
    for (size_t i = 1; i < a.size(); ++i) {
        double next = logaddexp(x, a[i] + log_complement(x));
        if (std::abs(next - x) * double(a.size() - i) < 1e-3 * std::abs(x)) return next;
        x = next;
    }
    return x;
}

// ---- the copy-number chain of one contig -------------------------------------

struct Chain {
    size_t n, steps;
    std::vector<double> prior, trans, emission, alpha, beta, posterior;  // trans: (steps - 1) * n * n
    double likelihood = 0;

    double step(size_t t, size_t a, size_t b) const { return trans[t * n * n + a * n + b]; }

    void forward_backward() {
        alpha.assign(steps * n, 0);
        beta.assign(steps * n, 0);
        posterior.assign(steps * n, 0);
        double terms[MAX_STATES];
        for (size_t c = 0; c < n; ++c) alpha[c] = prior[c] + emission[c];
        for (size_t t = 1; t < steps; ++t)
            for (size_t b = 0; b < n; ++b) {
                for (size_t a = 0; a < n; ++a) terms[a] = alpha[(t - 1) * n + a] + step(t - 1, a, b);
                alpha[t * n + b] = emission[t * n + b] + logsumexp(terms, n);
            }
        for (size_t t = steps - 1; t-- > 0;)
            for (size_t a = 0; a < n; ++a) {
                for (size_t b = 0; b < n; ++b) terms[b] = step(t, a, b) + emission[(t + 1) * n + b] + beta[(t + 1) * n + b];
                beta[t * n + a] = logsumexp(terms, n);
            }
        likelihood = logsumexp(&alpha[(steps - 1) * n], n);
        for (size_t t = 0; t < steps; ++t) {
            for (size_t c = 0; c < n; ++c) posterior[t * n + c] = alpha[t * n + c] + beta[t * n + c];
            double total = logsumexp(&posterior[t * n], n);
            for (size_t c = 0; c < n; ++c) posterior[t * n + c] -= total;
        }
    }

    std::vector<size_t> viterbi() const {
        std::vector<double> omega(n), next(n);
        std::vector<uint8_t> back(steps * n, 0);
        for (size_t c = 0; c < n; ++c) omega[c] = emission[c] + prior[c];
        for (size_t t = 1; t < steps; ++t) {
            for (size_t b = 0; b < n; ++b) {
                size_t best = 0;
                for (size_t a = 1; a < n; ++a)
                    if (step(t - 1, a, b) + omega[a] > step(t - 1, best, b) + omega[best]) best = a;
                back[t * n + b] = uint8_t(best);
                next[b] = emission[t * n + b] + (step(t - 1, best, b) + omega[best]);
            }
            omega.swap(next);
        }
        std::vector<size_t> path(steps);
        path[steps - 1] = std::max_element(omega.begin(), omega.end()) - omega.begin();
        for (size_t t = steps - 1; t > 0; --t) path[t - 1] = back[t * n + path[t]];
        return path;
    }

    // Log probability that every point of [start, end] is in one of the allowed states.
    double restricted(size_t start, size_t end, const std::vector<size_t>& allowed) const {
        std::vector<double> a, next(allowed.size()), terms(allowed.size());
        for (size_t c : allowed) a.push_back(alpha[start * n + c]);
        for (size_t t = start + 1; t <= end; ++t) {
            for (size_t j = 0; j < allowed.size(); ++j) {
                for (size_t i = 0; i < allowed.size(); ++i) terms[i] = a[i] + step(t - 1, allowed[i], allowed[j]);
                next[j] = emission[t * n + allowed[j]] + logsumexp(terms.data(), terms.size());
            }
            a.swap(next);
        }
        for (size_t i = 0; i < allowed.size(); ++i) a[i] += beta[end * n + allowed[i]];
        return logsumexp(a.data(), a.size()) - likelihood;
    }

    std::vector<size_t> all_but(size_t state) const {
        std::vector<size_t> out;
        for (size_t c = 0; c < n; ++c)
            if (c != state) out.push_back(c);
        return out;
    }

    double not_called_at(size_t t, size_t call) const {
        std::vector<double> terms;
        for (size_t c : all_but(call)) terms.push_back(posterior[t * n + c]);
        return logsumexp(terms.data(), terms.size());
    }

    double quality_some(size_t start, size_t end, size_t call) const { return phred(restricted(start, end, all_but(call))); }

    double quality_all(size_t start, size_t end, size_t call) const {
        std::vector<double> wrong;
        for (size_t t = start; t <= end; ++t) wrong.push_back(not_called_at(t, call));
        double quality = phred(log_any(wrong));
        if (quality < 60) {
            double exact = phred(log_complement(restricted(start, end, {call})));
            if (!std::isnan(exact)) return exact;
        }
        return quality;
    }

    double quality_start(size_t start, size_t call) const {
        if (start == 0) return phred(not_called_at(0, call));
        std::vector<double> terms;
        for (size_t previous = 0; previous < n; ++previous)
            for (size_t c : all_but(call))
                terms.push_back(alpha[(start - 1) * n + previous] + step(start - 1, previous, c) + emission[start * n + c] +
                                beta[start * n + c]);
        terms.push_back(alpha[(start - 1) * n + call] + step(start - 1, call, call) + emission[start * n + call] + beta[start * n + call]);
        return phred(logsumexp(terms.data(), terms.size()) - likelihood);
    }

    // QSE as gcnvkernel computes it, or with `corrected` as the forward-backward formula gives it (QSEC).
    double quality_end(size_t end, size_t call, bool corrected) const {
        if (end == steps - 1) return phred(not_called_at(end, call));
        std::vector<double> terms;
        for (size_t c : all_but(call))
            for (size_t next = 0; next < n; ++next)
                // beta belongs to the state at `end + 1`; gcnvkernel takes the state at `end`, which QSE keeps.
                terms.push_back(alpha[end * n + c] + step(end, c, next) + emission[(end + 1) * n + next] + beta[(end + 1) * n + (corrected ? next : c)]);
        terms.push_back(alpha[end * n + call] + step(end, call, call) + emission[(end + 1) * n + call] + beta[(end + 1) * n + call]);
        return phred(logsumexp(terms.data(), terms.size()) - likelihood);
    }
};

// ---- inputs ------------------------------------------------------------------

struct Shard {
    fs::path calls, model;
    IntervalTable list;
};

inline std::vector<Shard> read_shards(const std::vector<std::string>& calls, const std::vector<std::string>& models) {
    ensure(!calls.empty() && !models.empty(), "--calls-shard-path and --model-shard-path are required");
    ensure(calls.size() == models.size(), "the number of call shards and model shards must match");
    auto load = [](const fs::path& dir) { return read_interval_table(dir / "interval_list.tsv", nullptr, true); };
    std::vector<Shard> shards;
    for (auto& path : calls) shards.push_back({path, {}, load(path)});
    std::vector<std::pair<IntervalTable, fs::path>> fitted;
    for (auto& path : models) fitted.push_back({load(path), path});
    for (auto& s : shards) ensure(!s.list.intervals.empty(), "empty interval list in " + s.calls.string());
    for (auto& m : fitted) ensure(!m.first.intervals.empty(), "empty interval list in " + m.second.string());
    std::sort(shards.begin(), shards.end(), [](auto& a, auto& b) { return a.list.intervals[0] < b.list.intervals[0]; });
    std::sort(fitted.begin(), fitted.end(), [](auto& a, auto& b) { return a.first.intervals[0] < b.first.intervals[0]; });
    for (size_t i = 0; i < shards.size(); ++i) {
        ensure(shards[i].list.intervals == fitted[i].first.intervals, "the intervals of the call and model shards do not match");
        ensure(shards[i].list.dictionary.names == shards[0].list.dictionary.names, "the shards use different sequence dictionaries");
        shards[i].model = fitted[i].second;
    }
    return shards;
}

// ---- formatting --------------------------------------------------------------

// Java's Double.toString.
inline std::string java_double(double x) {
    double size = std::abs(x);
    if (std::isnan(x)) return "NaN";
    if (std::isinf(x)) return x > 0 ? "Infinity" : "-Infinity";
    char buf[64];
    bool plain = size == 0 || (size >= 1e-3 && size < 1e7);
    auto end = std::to_chars(buf, buf + sizeof buf, x, plain ? std::chars_format::fixed : std::chars_format::scientific).ptr;
    std::string s(buf, end);
    size_t e = s.find('e');
    std::string mantissa = s.substr(0, e);
    if (mantissa.find('.') == std::string::npos) mantissa += ".0";
    return e == std::string::npos ? mantissa : mantissa + "E" + std::to_string(std::stoi(s.substr(e + 1)));
}

inline std::string two_decimals(double x) {
    char buf[64];
    snprintf(buf, sizeof buf, "%.2f", x);
    return buf;
}

inline const std::vector<std::string> INTERVAL_HEADER = {
    "FORMAT=<ID=CN,Number=1,Type=Integer,Description=\"Copy number maximum a posteriori value\">",
    "FORMAT=<ID=CNLP,Number=.,Type=Integer,Description=\"Copy number log posterior (in Phred-scale) rounded down\">",
    "FORMAT=<ID=CNQ,Number=1,Type=Integer,Description=\"Genotype call quality as the difference between the best and second "
    "best phred-scaled log posterior scores\">",
    "FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">",
    "source=PostprocessGermlineCNVCalls",
    "INFO=<ID=END,Number=1,Type=Integer,Description=\"End coordinate of the variant\">"};

inline const std::vector<std::string> SEGMENT_HEADER = {
    "FILTER=<ID=FREQ,Description=\"Depth-only copy number record whose AF value is higher than user specified threshold\">",
    "FILTER=<ID=LOW_QS,Description=\"Depth-only copy number record whose QS value is lower than user specified threshold\">",
    "FORMAT=<ID=CN,Number=1,Type=Integer,Description=\"Segment most-likely copy-number call\">",
    "FORMAT=<ID=GT,Number=1,Type=String,Description=\"Segment genotype\">",
    "FORMAT=<ID=NP,Number=1,Type=Integer,Description=\"Number of points (i.e. targets or bins) in the segment\">",
    "FORMAT=<ID=QA,Number=1,Type=Integer,Description=\"Complementary Phred-scaled probability that all points (i.e. targets "
    "or bins) in the segment agree with the segment copy-number call\">",
    "FORMAT=<ID=QS,Number=1,Type=Integer,Description=\"Complementary Phred-scaled probability that at least one point (i.e. "
    "target or bin) in the segment agrees with the segment copy-number call\">",
    "FORMAT=<ID=QSE,Number=1,Type=Integer,Description=\"Complementary Phred-scaled probability that the segment end position "
    "is a genuine copy-number changepoint\">",
    "FORMAT=<ID=QSEC,Number=1,Type=Integer,Description=\"QSE computed with the backward probability of the state after the "
    "segment end; QSE keeps GATK's formula\">",
    "FORMAT=<ID=QSS,Number=1,Type=Integer,Description=\"Complementary Phred-scaled probability that the segment start "
    "position is a genuine copy-number changepoint\">",
    "INFO=<ID=END,Number=1,Type=Integer,Description=\"End coordinate of the variant\">",
    "gcnvVcfSchemaVersion=2.0",
    "source=PostprocessGermlineCNVCalls"};

// GT of a segment, as GATKSVVariantContextUtils builds it. Allele 1 is the record's only ALT, -1 is a no-call.
inline std::vector<int> segment_genotype(size_t call, size_t reference) {
    if (reference == 0) return {-1};
    if (reference == 1) return {call == reference ? 0 : 1};
    if (call > reference) return std::vector<int>(reference, -1);
    if (reference == 2) return {call == 0 ? 1 : 0, call < reference ? 1 : 0};
    std::vector<int> out;
    for (size_t i = 0; i < reference; ++i) out.push_back(i < call ? 0 : 1);
    return out;
}

}  // namespace post

// ---- the tool ------------------------------------------------------------------

inline void postprocess_calls(const Args& args) {
    using namespace post;
    ensure(args.has("sample-index"), "--sample-index is required");
    size_t index = args.count("sample-index", 0), autosomal = args.count("autosomal-ref-copy-number", 2);
    std::string intervals_out = args.required("output-genotyped-intervals");
    std::string segments_out = args.required("output-genotyped-segments");
    std::string ratios_out = args.required("output-denoised-copy-ratios");
    fs::path ploidy_dir = args.required("contig-ploidy-calls");

    auto shards = read_shards(args.all("calls-shard-path"), args.all("model-shard-path"));
    const Dictionary& dictionary = shards[0].list.dictionary;
    std::set<std::string> allosomal;
    for (auto& name : args.all("allosomal-contig")) {
        dictionary.contig(name);
        allosomal.insert(name);
    }
    if (allosomal.empty())
        fprintf(stderr, "warning: no allosomal contigs; the reference copy number is %zu everywhere\n", autosomal);

    Json config = Json::parse(read_file(shards[0].model / "calling_config.json"));
    size_t states = size_t(config.at("num_copy_number_states").number);
    ensure(states > 1 && states <= MAX_STATES, "unsupported number of copy-number states");
    double p_alt = config.at("p_alt").number, coherence = config.at("cnv_coherence_length").number;

    std::string folder = "SAMPLE_" + std::to_string(index), sample;
    std::vector<Interval> intervals;
    std::vector<double> class_posterior, emission, log_q, baseline, ratios;
    auto append = [](std::vector<double>& to, const fs::path& file, size_t expected) {
        auto values = read_values(file);
        ensure(values.size() == expected, file.string() + " does not match the interval list");
        to.insert(to.end(), values.begin(), values.end());
    };
    for (auto& shard : shards) {
        std::string name = lines_of(read_file(shard.calls / folder / "sample_name.txt")).at(0);
        ensure(sample.empty() || sample == name, "the shards hold different samples at index " + std::to_string(index));
        sample = name;
        size_t t = shard.list.intervals.size();
        intervals.insert(intervals.end(), shard.list.intervals.begin(), shard.list.intervals.end());
        append(class_posterior, shard.model / "log_q_tau_tk.tsv", 2 * t);
        append(emission, shard.calls / folder / "log_c_emission_tc.tsv", states * t);
        append(log_q, shard.calls / folder / "log_q_c_tc.tsv", states * t);
        append(baseline, shard.calls / folder / "baseline_copy_number_t.tsv", t);
        append(ratios, shard.calls / folder / "mu_denoised_copy_ratio_t.tsv", t);
    }
    std::map<uint32_t, size_t> per_contig;
    for (auto& i : intervals) ++per_contig[i.contig];
    for (auto& [contig, n] : per_contig)
        ensure(n > 1, "only one interval on " + dictionary.names[contig] + "; run FilterIntervals first");
    auto ploidy = read_ploidy_calls(ploidy_dir);
    ensure(ploidy.count(sample), "no ploidy calls for sample " + sample);

    // One record per interval.
    VcfWriter interval_vcf(intervals_out, INTERVAL_HEADER, dictionary.header, sample);
    for (size_t t = 0; t < intervals.size(); ++t) {
        const Interval& i = intervals[t];
        const std::string& contig = dictionary.names[i.contig];
        const double* q = &log_q[t * states];
        size_t best = std::max_element(q, q + states) - q;
        std::vector<int32_t> pl;
        for (size_t c = 0; c < states; ++c) pl.push_back(int32_t(std::floor(-PHRED_PER_NAT * (q[c] - q[best]))));
        std::vector<int32_t> ordered = pl;
        std::sort(ordered.begin(), ordered.end());
        size_t reference = allosomal.count(contig) ? size_t(baseline[t]) : autosomal;
        interval_vcf.add({contig, "N,<DEL>,<DUP>", i.start, i.end, false, 0, {best > reference ? 2 : best < reference ? 1 : 0},
                          {{"CN", {int32_t(best)}}, {"CNLP", pl}, {"CNQ", {ordered[1]}}}});
    }
    interval_vcf.close();
    fprintf(stderr, "%s: %zu intervals written to %s\n", sample.c_str(), intervals.size(), intervals_out.c_str());

    // Viterbi segments, one contig at a time.
    VcfWriter segment_vcf(segments_out, SEGMENT_HEADER, dictionary.header, sample);
    size_t segments = 0;
    for (size_t from = 0; from < intervals.size();) {
        size_t to = from;
        while (to < intervals.size() && intervals[to].contig == intervals[from].contig) ++to;
        const std::string& contig = dictionary.names[intervals[from].contig];
        ensure(ploidy[sample].contigs.count(contig), "no ploidy for " + contig + " in " + sample);
        size_t normal = ploidy[sample].contigs[contig];
        ensure(normal < states, "ploidy exceeds the highest copy number of the model");
        Chain chain;
        chain.n = states;
        chain.steps = to - from;
        chain.emission.assign(emission.begin() + from * states, emission.begin() + to * states);

        // Priors of the two interval classes: quiet and CNV-active.
        std::vector<double> quiet(states, p_alt), busy(states, 1.0 / double(states));
        quiet[normal] = 1 - double(states - 1) * p_alt;
        chain.prior.resize(states);
        for (size_t c = 0; c < states; ++c)
            chain.prior[c] = std::exp(class_posterior[2 * from]) * std::log(quiet[c]) +
                             std::exp(class_posterior[2 * from + 1]) * std::log(busy[c]);
        double total = logsumexp(chain.prior.data(), states);
        for (double& v : chain.prior) v -= total;
        chain.trans.resize((chain.steps - 1) * states * states);
        for (size_t t = 0; t + 1 < chain.steps; ++t) {
            const Interval &left = intervals[from + t], &right = intervals[from + t + 1];
            double distance = std::abs(0.5 * (double(right.start) + right.end) - 0.5 * (double(left.start) + left.end));
            double stay = std::exp(-distance / coherence);
            double weight[2] = {std::exp(class_posterior[2 * (from + t + 1)]), std::exp(class_posterior[2 * (from + t + 1) + 1])};
            for (size_t a = 0; a < states; ++a) {
                double* row = &chain.trans[t * states * states + a * states];
                for (size_t b = 0; b < states; ++b)
                    row[b] = weight[0] * std::log((1 - stay) * quiet[b] + (a == b ? stay : 0)) +
                             weight[1] * std::log((1 - stay) * busy[b] + (a == b ? stay : 0));
                double sum = logsumexp(row, states);
                for (size_t b = 0; b < states; ++b) row[b] -= sum;
            }
        }
        chain.forward_backward();
        auto path = chain.viterbi();

        for (size_t start = 0, end; start < chain.steps; start = end + 1) {
            size_t call = path[start];
            for (end = start; end + 1 < chain.steps && path[end + 1] == call;) ++end;
            double some = chain.quality_some(start, end, call), all = some, left = some, right = some, right_corrected = some;
            if (end > start) {
                all = chain.quality_all(start, end, call);
                left = chain.quality_start(start, call);
                right = chain.quality_end(end, call, false);
                right_corrected = chain.quality_end(end, call, true);
            }
            // The VCF holds the values rounded from the two decimals gcnvkernel writes.
            auto written = [](double v) { return to_double(two_decimals(v)); };
            auto rounded = [&](double v) { return std::vector<int32_t>{int32_t(std::floor(written(v) + 0.5))}; };
            size_t reference = allosomal.count(contig) ? normal : autosomal;
            const char* alleles = call > reference ? "N,<DUP>" : call < reference ? "N,<DEL>" : "N";
            segment_vcf.add({contig, alleles, intervals[from + start].start, intervals[from + end].end, true, float(written(some)),
                             segment_genotype(call, reference),
                             {{"CN", {int32_t(call)}}, {"NP", {int32_t(end - start + 1)}}, {"QA", rounded(all)},
                              {"QS", rounded(some)}, {"QSE", rounded(right)}, {"QSEC", rounded(right_corrected)},
                              {"QSS", rounded(left)}}});
            ++segments;
        }
        from = to;
    }
    segment_vcf.close();
    fprintf(stderr, "%s: %zu segments written to %s\n", sample.c_str(), segments, segments_out.c_str());

    std::string table;
    for (auto& line : dictionary.header) table += line + "\n";
    table += "@RG\tID:GATKCopyNumber\tSM:" + sample + "\nCONTIG\tSTART\tEND\tLINEAR_COPY_RATIO\n";
    for (size_t t = 0; t < intervals.size(); ++t)
        table += dictionary.names[intervals[t].contig] + "\t" + std::to_string(intervals[t].start) + "\t" +
                 std::to_string(intervals[t].end) + "\t" + java_double(ratios[t]) + "\n";
    write_file(ratios_out, table);
}
