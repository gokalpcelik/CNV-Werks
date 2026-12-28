// FilterIntervals.
#pragma once
#include "io.hpp"

// Apache Commons Math's default percentile estimate.
inline double percentile(const std::vector<double>& sorted, double p) {
    size_t n = sorted.size();
    if (n == 1) return sorted[0];
    double pos = p * (double(n) + 1) / 100;
    if (pos < 1) return sorted[0];
    if (pos >= double(n)) return sorted[n - 1];
    double lower = sorted[size_t(pos) - 1], upper = sorted[size_t(pos)];
    return lower + (pos - std::floor(pos)) * (upper - lower);
}

// The counts of `wanted`, in that order.
inline std::vector<double> subset_counts(const ReadCounts& sample, const std::vector<Interval>& wanted, const std::string& path) {
    if (sample.intervals == wanted) return sample.counts;
    std::map<Interval, double> at;
    for (size_t i = 0; i < sample.intervals.size(); ++i) at[sample.intervals[i]] = sample.counts[i];
    std::vector<double> out;
    for (auto& i : wanted) {
        auto it = at.find(i);
        ensure(it != at.end(), path + " does not contain all specified intervals");
        out.push_back(it->second);
    }
    return out;
}

inline void filter_intervals(const Args& args) {
    std::string output = args.required("output");
    auto inputs = args.all("input");
    bool has_annotated = args.has("annotated-intervals");
    ensure(has_annotated || !inputs.empty(), "must provide annotated intervals or counts");
    ensure(std::set<std::string>(inputs.begin(), inputs.end()).size() == inputs.size(), "duplicate read-count files");
    ensure(args.has("intervals"), "missing required argument -L");

    IntervalTable annotated;
    ReadCounts first;
    if (has_annotated) annotated = read_interval_table(args.required("annotated-intervals"), nullptr, true);
    if (!inputs.empty()) first = read_counts(inputs[0]);
    Dictionary dictionary = has_annotated ? annotated.dictionary : first.dictionary;
    std::vector<Interval> requested;
    for (auto& path : args.all("intervals")) {
        auto t = read_interval_table(path, &dictionary, fs::path(path).extension() == ".tsv");
        requested.insert(requested.end(), t.intervals.begin(), t.intervals.end());
    }
    requested = sort_and_merge(requested);
    fprintf(stderr, "After interval resolution, %zu intervals remain...\n", requested.size());

    // Keep the requested intervals that are also annotated and counted.
    std::map<Interval, size_t> row;
    for (size_t i = 0; i < annotated.intervals.size(); ++i) row[annotated.intervals[i]] = i;
    std::set<Interval> counted(first.intervals.begin(), first.intervals.end());
    std::vector<Interval> intervals;
    for (auto& i : requested)
        if ((!has_annotated || row.count(i)) && (inputs.empty() || counted.count(i))) intervals.push_back(i);
    ensure(!intervals.empty(), "at least one interval must remain after intersection");
    size_t total = intervals.size();
    fprintf(stderr, "After interval intersection, %zu intervals remain...\n", total);
    std::vector<char> mask(total, 0);
    auto report = [&](const std::string& what) {
        size_t n = std::count(mask.begin(), mask.end(), 0);
        ensure(n > 0, "filtering removed all intervals; select less strict filtering criteria");
        fprintf(stderr, "After applying %s filter, %zu / %zu intervals remain...\n", what.c_str(), n, total);
    };

    if (has_annotated) {
        struct Filter {
            const std::vector<double>* values;
            const char* name;
            double low, high;
        } filters[] = {{&annotated.gc, "gc-content", 0.1, 0.9},
                       {&annotated.mappability, "mappability", 0.9, 1.0},
                       {&annotated.segdup, "segmental-duplication-content", 0.0, 0.5}};
        for (auto& f : filters) {
            if (f.values->empty()) continue;
            double low = args.real(std::string("minimum-") + f.name, f.low), high = args.real(std::string("maximum-") + f.name, f.high);
            for (size_t i = 0; i < total; ++i) {
                double v = (*f.values)[row[intervals[i]]];
                if (!(low <= v && v <= high)) mask[i] = 1;
            }
            report(f.name);
        }
    }

    if (!inputs.empty()) {
        double threshold = args.real("low-count-filter-count-threshold", 10);
        double low_percent = args.real("low-count-filter-percentage-of-samples", 50);
        double min_p = args.real("extreme-count-filter-minimum-percentile", 1);
        double max_p = args.real("extreme-count-filter-maximum-percentile", 99);
        double extreme_percent = args.real("extreme-count-filter-percentage-of-samples", 90);
        // HDF5 serialises its calls, so files are read one after another.
        std::vector<std::vector<double>> matrix = {subset_counts(first, intervals, inputs[0])};
        for (size_t s = 1; s < inputs.size(); ++s) matrix.push_back(subset_counts(read_counts(inputs[s]), intervals, inputs[s]));
        double samples = double(matrix.size());
        for (size_t i = 0; i < total; ++i) {
            if (mask[i]) continue;
            size_t low = 0;
            for (auto& r : matrix) low += r[i] < threshold;
            if (double(low) > low_percent * samples / 100) mask[i] = 1;
        }
        report("low-count");
        std::vector<std::pair<double, double>> bounds(matrix.size());
        parallel_for(matrix.size(), [&](size_t s) {
            std::vector<double> kept;
            for (size_t i = 0; i < total; ++i)
                if (!mask[i]) kept.push_back(matrix[s][i]);
            std::sort(kept.begin(), kept.end());
            bounds[s] = {min_p == 0 ? 0 : percentile(kept, min_p), max_p == 0 ? 0 : percentile(kept, max_p)};
        });
        for (size_t i = 0; i < total; ++i) {
            if (mask[i]) continue;
            size_t outside = 0;
            for (size_t s = 0; s < matrix.size(); ++s) outside += !(bounds[s].first <= matrix[s][i] && matrix[s][i] <= bounds[s].second);
            if (double(outside) > extreme_percent * samples / 100) mask[i] = 1;
        }
        report("extreme-count");
    }

    // Drop intervals that are alone on their contig.
    std::map<uint32_t, size_t> per_contig;
    for (size_t i = 0; i < total; ++i)
        if (!mask[i]) ++per_contig[intervals[i].contig];
    for (size_t i = 0; i < total; ++i)
        if (!mask[i] && per_contig[intervals[i].contig] == 1) mask[i] = 1;

    std::string text;
    for (auto& line : dictionary.header) text += line + "\n";
    size_t kept = 0;
    for (size_t i = 0; i < total; ++i) {
        if (mask[i]) continue;
        auto& v = intervals[i];
        text += dictionary.names[v.contig] + "\t" + std::to_string(v.start) + "\t" + std::to_string(v.end) + "\t+\t.\n";
        ++kept;
    }
    ensure(kept > 0, "filtering removed all intervals");
    fprintf(stderr, "%zu / %zu intervals passed all filters...\n", kept, total);
    write_file(output, text);
}
