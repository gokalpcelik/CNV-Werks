// Read counts (HDF5), interval lists and ploidy calls.
#pragma once
#include <hdf5.h>

#include <cstdint>
#include <set>
#include <tuple>

#include "util.hpp"

struct Interval {
    uint32_t contig, start, end;
    bool operator<(const Interval& o) const { return std::tie(contig, start, end) < std::tie(o.contig, o.start, o.end); }
    bool operator==(const Interval& o) const { return contig == o.contig && start == o.start && end == o.end; }
};

struct Dictionary {
    std::vector<std::string> header, names;
    std::map<std::string, uint32_t> index;

    static Dictionary from_header(std::vector<std::string> header) {
        Dictionary d;
        for (auto& line : header) {
            if (line.rfind("@SQ", 0) != 0) continue;
            for (auto& f : split(line, '\t'))
                if (f.rfind("SN:", 0) == 0) {
                    d.index[f.substr(3)] = uint32_t(d.names.size());
                    d.names.push_back(f.substr(3));
                }
        }
        d.header = std::move(header);
        return d;
    }
    uint32_t contig(const std::string& name) const {
        auto it = index.find(name);
        ensure(it != index.end(), "contig " + name + " is not in the sequence dictionary");
        return it->second;
    }
};

struct H5 {
    hid_t id;
    herr_t (*close)(hid_t);
    H5(hid_t id, herr_t (*close)(hid_t), const std::string& what) : id(id), close(close) { ensure(id >= 0, "HDF5: " + what); }
    ~H5() { close(id); }
    H5(const H5&) = delete;
};

inline size_t h5_size(hid_t dataset) {
    H5 space(H5Dget_space(dataset), H5Sclose, "dataspace");
    return size_t(H5Sget_simple_extent_npoints(space.id));
}

inline std::vector<std::string> h5_strings(hid_t file, const char* name) {
    H5 ds(H5Dopen2(file, name, H5P_DEFAULT), H5Dclose, name);
    H5 stored(H5Dget_type(ds.id), H5Tclose, name);
    H5 memory(H5Tcopy(H5T_C_S1), H5Tclose, name);
    H5Tset_size(memory.id, H5T_VARIABLE);
    H5Tset_cset(memory.id, H5Tget_cset(stored.id));
    std::vector<char*> raw(h5_size(ds.id));
    ensure(H5Dread(ds.id, memory.id, H5S_ALL, H5S_ALL, H5P_DEFAULT, raw.data()) >= 0, std::string("reading ") + name);
    std::vector<std::string> out;
    for (char* s : raw) {
        out.emplace_back(s ? s : "");
        H5free_memory(s);
    }
    return out;
}

inline std::vector<double> h5_doubles(hid_t file, const char* name) {
    H5 ds(H5Dopen2(file, name, H5P_DEFAULT), H5Dclose, name);
    std::vector<double> out(h5_size(ds.id));
    ensure(H5Dread(ds.id, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data()) >= 0, std::string("reading ") + name);
    return out;
}

struct ReadCounts {
    std::string sample;
    Dictionary dictionary;
    std::vector<Interval> intervals;
    std::vector<double> counts;
};

inline ReadCounts read_counts(const std::string& path) {
    H5 file(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose, "cannot open " + path);
    ReadCounts r;
    r.sample = h5_strings(file.id, "sample_metadata/sample_name").at(0);
    std::vector<std::string> header;
    for (auto& block : h5_strings(file.id, "locatable_metadata/sequence_dictionary"))
        for (auto& line : lines_of(block)) header.push_back(line);
    r.dictionary = Dictionary::from_header(header);
    std::vector<uint32_t> contigs;
    for (auto& n : h5_strings(file.id, "intervals/indexed_contig_names")) contigs.push_back(r.dictionary.contig(n));
    auto table = h5_doubles(file.id, "intervals/transposed_index_start_end");
    r.counts = h5_doubles(file.id, "counts/values");
    size_t n = r.counts.size();
    ensure(table.size() == 3 * n, "interval table does not match the counts in " + path);
    for (size_t i = 0; i < n; ++i)
        r.intervals.push_back({contigs.at(size_t(table[i])), uint32_t(table[n + i]), uint32_t(table[2 * n + i])});
    return r;
}

struct IntervalTable {
    Dictionary dictionary;
    std::vector<Interval> intervals;
    std::vector<double> gc, mappability, segdup;  // empty when the column is absent
};

// A Picard .interval_list, or with `columns` a GATK table with a header of column names.
inline IntervalTable read_interval_table(const fs::path& path, const Dictionary* dictionary, bool columns) {
    std::vector<std::string> header, rows, names;
    for (auto& line : lines_of(read_file(path))) {
        if (line.empty()) continue;
        if (line[0] == '@') header.push_back(line);
        else if (columns && names.empty()) names = split(line, '\t');
        else rows.push_back(line);
    }
    IntervalTable t;
    t.dictionary = dictionary ? *dictionary : Dictionary::from_header(header);
    const std::pair<const char*, std::vector<double>*> annotations[] = {
        {"GC_CONTENT", &t.gc}, {"MAPPABILITY", &t.mappability}, {"SEGMENTAL_DUPLICATION_CONTENT", &t.segdup}};
    for (auto& row : rows) {
        auto f = split(row, '\t');
        ensure(f.size() >= 3, "short row in " + path.string());
        t.intervals.push_back({t.dictionary.contig(f[0]), uint32_t(std::stoul(f[1])), uint32_t(std::stoul(f[2]))});
        for (auto& [name, values] : annotations) {
            auto it = std::find(names.begin(), names.end(), name);
            if (it != names.end()) values->push_back(to_double(f.at(it - names.begin())));
        }
    }
    return t;
}

inline std::vector<Interval> sort_and_merge(std::vector<Interval> intervals) {
    std::sort(intervals.begin(), intervals.end());
    std::vector<Interval> out;
    for (auto& i : intervals) {
        if (!out.empty() && out.back().contig == i.contig && i.start <= out.back().end) out.back().end = std::max(out.back().end, i.end);
        else out.push_back(i);
    }
    return out;
}

struct SamplePloidy {
    double depth = 0, average_ploidy = 0;
    std::map<std::string, size_t> contigs;
};

inline std::vector<std::vector<std::string>> read_rows(const fs::path& path) {
    std::vector<std::vector<std::string>> rows;
    for (auto& line : lines_of(read_file(path)))
        if (!line.empty() && line[0] != '@') rows.push_back(split(line, '\t'));
    ensure(!rows.empty(), path.string() + " is empty");
    return rows;
}

inline size_t column(const std::vector<std::string>& header, const std::string& name) {
    auto it = std::find(header.begin(), header.end(), name);
    ensure(it != header.end(), "no column " + name);
    return it - header.begin();
}

inline std::map<std::string, SamplePloidy> read_ploidy_calls(const fs::path& dir) {
    std::map<std::string, SamplePloidy> out;
    for (size_t index = 0;; ++index) {
        fs::path sample = dir / ("SAMPLE_" + std::to_string(index));
        if (!fs::is_directory(sample)) break;
        std::string name = lines_of(read_file(sample / "sample_name.txt")).at(0);
        SamplePloidy p;
        auto depth = read_rows(sample / "global_read_depth.tsv");
        p.depth = to_double(depth.at(1).at(column(depth[0], "GLOBAL_READ_DEPTH")));
        p.average_ploidy = to_double(depth.at(1).at(column(depth[0], "AVERAGE_PLOIDY")));
        auto ploidy = read_rows(sample / "contig_ploidy.tsv");
        for (size_t i = 1; i < ploidy.size(); ++i)
            p.contigs[ploidy[i].at(column(ploidy[0], "CONTIG"))] = std::stoul(ploidy[i].at(column(ploidy[0], "PLOIDY")));
        out[name] = p;
    }
    ensure(!out.empty(), "no SAMPLE_n directories in " + dir.string());
    return out;
}
