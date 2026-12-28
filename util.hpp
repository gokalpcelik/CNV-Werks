// Errors, threads, text files, a small JSON reader and GATK-style arguments.
#pragma once
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <atomic>
#include <vector>

namespace fs = std::filesystem;
using std::size_t;

[[noreturn]] inline void fail(const std::string& message) { throw std::runtime_error(message); }
inline void ensure(bool ok, const std::string& message) {
    if (!ok) fail(message);
}

inline int THREADS = 8;

// Runs f(i) for i in [0, n) on THREADS threads.
template <class F>
void parallel_for(size_t n, F f) {
    size_t workers = std::min<size_t>(THREADS, n);
    if (workers <= 1) {
        for (size_t i = 0; i < n; ++i) f(i);
        return;
    }
    std::atomic<size_t> next{0};
    std::vector<std::thread> pool;
    std::vector<std::exception_ptr> errors(workers);
    for (size_t w = 0; w < workers; ++w)
        pool.emplace_back([&, w] {
            try {
                for (size_t i; (i = next++) < n;) f(i);
            } catch (...) {
                errors[w] = std::current_exception();
            }
        });
    for (auto& t : pool) t.join();
    for (auto& e : errors)
        if (e) std::rethrow_exception(e);
}

inline std::string read_file(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    ensure(bool(in), "cannot read " + path.string());
    std::ostringstream s;
    s << in.rdbuf();
    return s.str();
}

inline void write_file(const fs::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary);
    out << text;
    ensure(bool(out), "cannot write " + path.string());
}

inline std::vector<std::string> split(const std::string& text, char sep) {
    std::vector<std::string> out;
    size_t from = 0;
    for (size_t at; (at = text.find(sep, from)) != std::string::npos; from = at + 1) out.push_back(text.substr(from, at - from));
    out.push_back(text.substr(from));
    return out;
}

inline std::vector<std::string> lines_of(const std::string& text) {
    auto lines = split(text, '\n');
    if (!lines.empty() && lines.back().empty()) lines.pop_back();
    return lines;
}

inline double to_double(const std::string& s) {
    char* end = nullptr;
    double v = std::strtod(s.c_str(), &end);
    ensure(end != s.c_str(), "bad number '" + s + "'");
    return v;
}

// Formats a double like Python's repr, which gcnvkernel writes.
inline std::string py_float(double x) {
    if (std::isnan(x)) return "nan";
    if (std::isinf(x)) return x > 0 ? "inf" : "-inf";
    char buf[64];
    auto sci = std::to_chars(buf, buf + sizeof buf, x, std::chars_format::scientific);
    std::string s(buf, sci.ptr);
    size_t e = s.find('e');
    int exponent = std::atoi(s.c_str() + e + 1);
    if (x != 0.0 && (exponent < -4 || exponent >= 16)) return s;
    auto plain = std::to_chars(buf, buf + sizeof buf, x, std::chars_format::fixed);
    std::string p(buf, plain.ptr);
    if (p.find('.') == std::string::npos) p += ".0";
    return p;
}

inline void push_rows(std::string& s, const double* values, size_t n, size_t cols) {
    for (size_t i = 0; i < n; ++i) {
        s += py_float(values[i]);
        s += (i + 1) % cols == 0 ? '\n' : '\t';
    }
}

// cols == 0 writes a vector, otherwise an (n / cols) x cols matrix.
inline void write_array(const fs::path& path, const double* values, size_t n, size_t cols, const std::string& comment = "") {
    std::string s = "@CO\tshape:(" + std::to_string(cols ? n / cols : n) + (cols ? ", " + std::to_string(cols) : ",") + ")\n@CO\tdtype:float64\n";
    if (!comment.empty()) s += comment + "\n";
    size_t width = cols ? cols : 1;
    for (size_t i = 0; i < width; ++i) s += (i ? "\t" : "") + std::string("VALUE_") + std::to_string(i);
    s += "\n";
    push_rows(s, values, n, width);
    write_file(path, s);
}

// All values of a table, row by row, ignoring comments and the column names.
inline std::vector<double> read_values(const fs::path& path) {
    std::vector<double> out;
    bool header = true;
    for (auto& line : lines_of(read_file(path))) {
        if (line.empty() || line[0] == '@') continue;
        if (header) {
            header = false;
            continue;
        }
        for (auto& field : split(line, '\t')) out.push_back(to_double(field));
    }
    return out;
}

// Minimal JSON: enough for gcnvkernel's configuration files and the test reference.
struct Json {
    enum Kind { Null, Bool, Number, String, Array, Object } kind = Null;
    double number = 0;
    bool flag = false;
    std::string text;
    std::vector<Json> items;
    std::map<std::string, Json> fields;

    const Json& at(const std::string& key) const {
        auto it = fields.find(key);
        ensure(it != fields.end(), "missing JSON key " + key);
        return it->second;
    }
    // All numbers and booleans below this value, in order.
    void flatten(std::vector<double>& out) const {
        if (kind == Array)
            for (auto& v : items) v.flatten(out);
        else
            out.push_back(kind == Bool ? double(flag) : number);
    }
    std::vector<double> numbers() const {
        std::vector<double> out;
        flatten(out);
        return out;
    }

    static Json parse(const std::string& s) {
        size_t at = 0;
        return value(s, at);
    }

  private:
    static void space(const std::string& s, size_t& at) {
        while (at < s.size() && (std::isspace((unsigned char)s[at]) || s[at] == ',' || s[at] == ':')) ++at;
    }
    static std::string quoted(const std::string& s, size_t& at) {
        std::string out;
        for (++at; at < s.size() && s[at] != '"'; ++at) out += s[at] == '\\' ? s[++at] : s[at];
        ++at;
        return out;
    }
    static Json value(const std::string& s, size_t& at) {
        space(s, at);
        ensure(at < s.size(), "truncated JSON");
        Json v;
        if (s[at] == '{') {
            v.kind = Object;
            for (++at, space(s, at); at < s.size() && s[at] != '}'; space(s, at)) {
                std::string key = quoted(s, at);
                v.fields[key] = value(s, at);
            }
            ++at;
        } else if (s[at] == '[') {
            v.kind = Array;
            for (++at, space(s, at); at < s.size() && s[at] != ']'; space(s, at)) v.items.push_back(value(s, at));
            ++at;
        } else if (s[at] == '"') {
            v.kind = String;
            v.text = quoted(s, at);
        } else if (s.compare(at, 4, "true") == 0 || s.compare(at, 5, "false") == 0) {
            v.kind = Bool;
            v.flag = s[at] == 't';
            at += v.flag ? 4 : 5;
        } else if (s.compare(at, 4, "null") == 0) {
            at += 4;
        } else {
            v.kind = Number;
            char* end = nullptr;
            v.number = std::strtod(s.c_str() + at, &end);
            ensure(end != s.c_str() + at, "bad JSON");
            at = end - s.c_str();
        }
        return v;
    }
};

struct Args {
    std::map<std::string, std::vector<std::string>> values;

    static std::string canonical(const std::string& name) {
        if (name == "-I") return "input";
        if (name == "-L") return "intervals";
        if (name == "-O") return "output";
        if (name == "-imr") return "interval-merging-rule";
        return name.substr(std::min(name.find_first_not_of('-'), name.size()));
    }

    static void collect(const std::vector<std::string>& argv, std::map<std::string, std::vector<std::string>>& out,
                        std::map<std::string, std::vector<std::string>>& files, int depth) {
        for (size_t i = 0; i < argv.size(); i += 2) {
            ensure(argv[i].rfind("-", 0) == 0, "unexpected argument " + argv[i]);
            ensure(i + 1 < argv.size(), argv[i] + " needs a value");
            if (canonical(argv[i]) == "arguments_file") {
                ensure(depth <= 3, "arguments files nested too deeply");
                std::istringstream in(read_file(argv[i + 1]));
                std::vector<std::string> words;
                for (std::string w; in >> w;) words.push_back(w);
                std::map<std::string, std::vector<std::string>> nested;
                collect(words, nested, files, depth + 1);
                for (auto& [k, v] : nested) files[k].insert(files[k].end(), v.begin(), v.end());
            } else {
                out[canonical(argv[i])].push_back(argv[i + 1]);
            }
        }
    }

    // The command line wins over an arguments file.
    static Args parse(const std::vector<std::string>& argv, const std::vector<std::string>& known) {
        Args a;
        std::map<std::string, std::vector<std::string>> files;
        collect(argv, a.values, files, 0);
        for (auto& [k, v] : files) a.values.emplace(k, v);
        for (auto& [k, v] : a.values) {
            bool ignored = k == "tmp-dir" || k == "verbosity" || k == "interval-merging-rule";
            ensure(ignored || std::find(known.begin(), known.end(), k) != known.end(), "unknown argument --" + k);
        }
        return a;
    }

    std::vector<std::string> all(const std::string& key) const {
        auto it = values.find(key);
        return it == values.end() ? std::vector<std::string>{} : it->second;
    }
    bool has(const std::string& key) const { return values.count(key) > 0; }
    std::string required(const std::string& key) const {
        auto v = all(key);
        ensure(v.size() == 1, "exactly one --" + key + " is required");
        return v[0];
    }
    double real(const std::string& key, double fallback) const { return has(key) ? to_double(required(key)) : fallback; }
    size_t count(const std::string& key, size_t fallback) const {
        if (!has(key)) return fallback;
        double v = to_double(required(key));
        ensure(v >= 0 && v == std::floor(v), "--" + key + " needs a whole number, 0 or more");
        return size_t(v);
    }
    bool flag(const std::string& key, bool fallback) const {
        if (!has(key)) return fallback;
        std::string v = required(key);
        ensure(v == "true" || v == "false", "--" + key + " must be true or false");
        return v == "true";
    }
};
