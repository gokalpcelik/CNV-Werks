// VCF output through htslib: plain text, or BGZF with a tabix index when the name ends in ".gz".
#pragma once
#include <htslib/tbx.h>
#include <htslib/vcf.h>

#include <cstdint>

#include "util.hpp"

// One single-sample VCF. Records must be grouped by contig and sorted by start.
class VcfWriter {
  public:
    struct Record {
        std::string contig, alleles;  // alleles: REF, then ALTs, comma separated
        uint32_t start, end;          // 1-based, inclusive
        bool has_quality = false;
        float quality = 0;
        std::vector<int> genotype;    // allele numbers, -1 for a no-call
        std::vector<std::pair<const char*, std::vector<int32_t>>> values;  // FORMAT fields after GT
    };

    // `meta` are header lines without "##"; `sam_header` supplies the contigs from its @SQ lines.
    VcfWriter(const fs::path& path, const std::vector<std::string>& meta, const std::vector<std::string>& sam_header,
              const std::string& sample)
        : path_(path), compressed_(path.extension() == ".gz") {
        file_ = hts_open(path_.c_str(), compressed_ ? "wz" : "w");
        ensure(file_ != nullptr, "cannot write " + path_.string());
        header_ = bcf_hdr_init("w");
        record_ = bcf_init();
        ensure(header_ && record_, "htslib could not start a VCF");
        ensure(bcf_hdr_set_version(header_, "VCFv4.2") == 0, "htslib could not set the VCF version");
        for (auto& line : meta) append("##" + line);
        for (auto& line : sam_header) {
            if (line.rfind("@SQ", 0) != 0) continue;
            std::string id, length, assembly;
            std::istringstream fields(line);
            for (std::string f; std::getline(fields, f, '\t');) {
                if (f.rfind("SN:", 0) == 0) id = f.substr(3);
                if (f.rfind("LN:", 0) == 0) length = f.substr(3);
                if (f.rfind("AS:", 0) == 0) assembly = f.substr(3);
            }
            append("##contig=<ID=" + id + ",length=" + length + (assembly.empty() ? "" : ",assembly=" + assembly) + ">");
        }
        ensure(bcf_hdr_add_sample(header_, sample.c_str()) == 0, "bad sample name " + sample);
        ensure(bcf_hdr_sync(header_) == 0 && bcf_hdr_write(file_, header_) == 0, "cannot write the header of " + path_.string());
    }

    VcfWriter(const VcfWriter&) = delete;

    ~VcfWriter() {
        if (record_) bcf_destroy(record_);
        if (header_) bcf_hdr_destroy(header_);
        if (file_) hts_close(file_);
    }

    void add(const Record& r) {
        bcf_clear(record_);
        record_->rid = bcf_hdr_name2id(header_, r.contig.c_str());
        ensure(record_->rid >= 0, "contig " + r.contig + " is not in the VCF header");
        record_->pos = hts_pos_t(r.start) - 1;
        if (r.has_quality) record_->qual = r.quality;
        else bcf_float_set_missing(record_->qual);
        std::string id = "CNV_" + r.contig + "_" + std::to_string(r.start) + "_" + std::to_string(r.end);
        int32_t end = int32_t(r.end);
        ensure(bcf_update_id(header_, record_, id.c_str()) == 0 &&
                   bcf_update_alleles_str(header_, record_, r.alleles.c_str()) == 0 &&
                   bcf_update_info_int32(header_, record_, "END", &end, 1) == 0,
               "htslib could not build a record");
        std::vector<int32_t> genotype;
        for (int a : r.genotype) genotype.push_back(a < 0 ? bcf_gt_missing : bcf_gt_unphased(a));
        ensure(bcf_update_genotypes(header_, record_, genotype.data(), int(genotype.size())) == 0, "htslib could not set GT");
        for (auto& [key, values] : r.values)
            ensure(bcf_update_format_int32(header_, record_, key, values.data(), int(values.size())) == 0,
                   std::string("htslib could not set ") + key);
        ensure(bcf_write(file_, header_, record_) == 0, "cannot write " + path_.string());
    }

    // Flushes the file and, for a compressed one, writes its .tbi index.
    void close() {
        int status = hts_close(file_);
        file_ = nullptr;
        ensure(status == 0, "cannot write " + path_.string());
        if (compressed_) ensure(tbx_index_build(path_.c_str(), 0, &tbx_conf_vcf) == 0, "cannot index " + path_.string());
    }

  private:
    void append(const std::string& line) {
        ensure(bcf_hdr_append(header_, line.c_str()) == 0, "bad VCF header line " + line);
    }

    fs::path path_;
    bool compressed_;
    htsFile* file_ = nullptr;
    bcf_hdr_t* header_ = nullptr;
    bcf1_t* record_ = nullptr;
};
