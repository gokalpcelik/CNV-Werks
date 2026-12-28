// Every option of every tool: the help text and the list of accepted arguments come from these tables.
#pragma once
#include <cstdio>
#include <string>
#include <vector>

struct Option {
    const char* name;   // without the leading "--"; nullptr starts a section titled `help`
    const char* value;  // placeholder shown after the name
    const char* fallback;
    const char* help;
    const char* short_name = nullptr;
};

struct Tool {
    const char* name;
    const char* summary;
    const char* usage;
    std::vector<Option> options;

    std::vector<std::string> arguments() const {
        std::vector<std::string> out;
        for (auto& o : options)
            if (o.name) out.push_back(o.name);
        return out;
    }
};

inline Option section(const char* title) { return {nullptr, nullptr, nullptr, title}; }

// Inference options, with the defaults that differ between the two models.
inline void add_inference_options(std::vector<Option>& o, bool ploidy) {
    auto d = [&](const char* p, const char* c) { return ploidy ? p : c; };
    o.insert(o.end(), {
        section("Inference"),
        {"random-seed", "INT", "1984", "Seed of the random number generators, as in GATK"},
        {"learning-rate", "NUM", d("0.05", "0.01"), "Adamax learning rate"},
        {"adamax-beta-1", "NUM", "0.9", "Adamax first moment decay"},
        {"adamax-beta-2", "NUM", d("0.999", "0.99"), "Adamax second moment decay"},
        {"max-advi-iter-first-epoch", "INT", d("1000", "5000"), "Iteration limit of the first epoch (warm-up in the CNV caller)"},
        {"max-advi-iter-subsequent-epochs", "INT", d("1000", "200"), "Iteration limit of each later epoch"},
        {"min-training-epochs", "INT", d("20", "10"), "Fewest epochs before stopping"},
        {"max-training-epochs", "INT", d("100", "50"), "Most epochs"},
        {"initial-temperature", "NUM", d("2.0", "1.5"), "Starting annealing temperature (1 or higher)"},
        {"num-thermal-advi-iters", "INT", d("5000", "2500"), "Iterations over which the temperature falls to 1"},
        {"convergence-snr-averaging-window", "INT", d("5000", "500"), "Iterations in the ELBO signal-to-noise estimate"},
        {"convergence-snr-trigger-threshold", "NUM", "0.1", "Signal-to-noise ratio below which convergence countdown starts"},
        {"convergence-snr-countdown-window", "INT", "10", "Iterations below the threshold needed to converge"},
        section("Copy-number calling"),
        {"log-emission-samples-per-round", "INT", d("2000", "50"), "Posterior samples per emission sampling round"},
        {"log-emission-sampling-median-rel-error", "NUM", d("0.0005", "0.005"), "Stop sampling below this median relative error"},
        {"log-emission-sampling-rounds", "INT", d("100", "10"), "Most sampling rounds"},
        {"max-calling-iters", "INT", d("1", "10"), "Most sampling and calling iterations per epoch"},
        {"caller-update-convergence-threshold", "NUM", "0.001", "Calls have converged when they change less than this"},
        {"caller-external-admixing-rate", "NUM", d("0.75", "1.0"), "Weight of the new calls after an epoch (0 to 1)"},
    });
    if (!ploidy)
        o.push_back({"caller-internal-admixing-rate", "NUM", "0.75", "Weight of the new calls within the calling loop (0 to 1)"});
}

inline const Tool& filter_tool() {
    static const Tool tool = {
        "FilterIntervals",
        "Removes intervals that are hard to call, by annotation and by read counts.",
        "-L intervals -I counts.hdf5 ... [--annotated-intervals annotated.tsv] -O filtered.interval_list",
        {section("Input and output"),
         {"intervals", "FILE", "required", "Intervals to filter (interval_list or .tsv); may be repeated", "-L"},
         {"input", "FILE", nullptr, "Read counts (.hdf5), once per sample", "-I"},
         {"annotated-intervals", "FILE", nullptr, "Intervals with GC, mappability and segmental duplication columns"},
         {"output", "FILE", "required", "Filtered interval list", "-O"},
         section("Annotation filters (need --annotated-intervals)"),
         {"minimum-gc-content", "NUM", "0.1", "Lowest GC content kept"},
         {"maximum-gc-content", "NUM", "0.9", "Highest GC content kept"},
         {"minimum-mappability", "NUM", "0.9", "Lowest mappability kept"},
         {"maximum-mappability", "NUM", "1.0", "Highest mappability kept"},
         {"minimum-segmental-duplication-content", "NUM", "0.0", "Lowest segmental duplication content kept"},
         {"maximum-segmental-duplication-content", "NUM", "0.5", "Highest segmental duplication content kept"},
         section("Count filters (need -I)"),
         {"low-count-filter-count-threshold", "INT", "10", "A count below this is low"},
         {"low-count-filter-percentage-of-samples", "NUM", "50", "Drop an interval that is low in more than this % of samples"},
         {"extreme-count-filter-minimum-percentile", "NUM", "1", "Lower percentile of each sample's counts"},
         {"extreme-count-filter-maximum-percentile", "NUM", "99", "Upper percentile of each sample's counts"},
         {"extreme-count-filter-percentage-of-samples", "NUM", "90", "Drop an interval outside them in more than this % of samples"}}};
    return tool;
}

inline const Tool& ploidy_tool() {
    static const Tool tool = [] {
        Tool t = {
            "DetermineGermlineContigPloidy",
            "Calls the ploidy of each contig in each sample. With --model it runs in case mode.",
            "-I counts.hdf5 ... --contig-ploidy-priors priors.tsv -O DIR --output-prefix NAME",
            {section("Input and output"),
             {"input", "FILE", "required", "Read counts (.hdf5), once per sample; two or more in cohort mode", "-I"},
             {"output", "DIR", "required", "Output directory", "-O"},
             {"output-prefix", "NAME", "required", "Prefix of the -model and -calls directories"},
             {"model", "DIR", nullptr, "Model of an earlier cohort run; selects case mode"},
             {"contig-ploidy-priors", "FILE", nullptr, "Prior table; required in cohort mode, not allowed in case mode"},
             {"intervals", "FILE", "all", "Intervals to use; cohort mode only", "-L"},
             section("Model"),
             {"mapping-error-rate", "NUM", "0.3", "Typical mapping error rate"},
             {"mean-bias-standard-deviation", "NUM", "1.0", "Prior width of the per-contig mean bias; cohort mode only"},
             {"global-psi-scale", "NUM", "0.001", "Prior scale of per-contig unexplained variance; cohort mode only"},
             {"sample-psi-scale", "NUM", "0.0001", "Prior scale of per-sample unexplained variance"}}};
        add_inference_options(t.options, true);
        return t;
    }();
    return tool;
}

inline const Tool& caller_tool() {
    static const Tool tool = [] {
        Tool t = {
            "GermlineCNVCaller",
            "Denoises read counts and calls germline copy number. Options marked [model] come from\n"
            "the model in case mode and may not be given there.",
            "--run-mode COHORT|CASE -I counts.hdf5 ... --contig-ploidy-calls DIR -O DIR --output-prefix NAME",
            {section("Input and output"),
             {"run-mode", "MODE", "required", "COHORT fits a new model, CASE applies one"},
             {"input", "FILE", "required", "Read counts (.hdf5), once per sample; two or more in cohort mode", "-I"},
             {"contig-ploidy-calls", "DIR", "required", "The -calls directory of DetermineGermlineContigPloidy"},
             {"output", "DIR", "required", "Output directory", "-O"},
             {"output-prefix", "NAME", "required", "Prefix of the -model, -calls and -tracking directories"},
             {"model", "DIR", nullptr, "Model of an earlier cohort run; required in case mode only"},
             {"intervals", "FILE", "all", "Intervals to use [model]", "-L"},
             {"annotated-intervals", "FILE", nullptr, "Intervals with GC content; turns on GC bias modelling [model]"},
             section("Denoising model"),
             {"enable-bias-factors", "true|false", "true", "Discover bias factors [model]"},
             {"max-bias-factors", "INT", "6", "Most bias factors [model]"},
             {"mapping-error-rate", "NUM", "0.01", "Typical mapping error rate"},
             {"interval-psi-scale", "NUM", "0.01", "Prior scale of per-interval unexplained variance [model]"},
             {"sample-psi-scale", "NUM", "0.01", "Prior scale of per-sample unexplained variance"},
             {"depth-correction-tau", "NUM", "10000", "Precision pinning read depth to its initial estimate"},
             {"log-mean-bias-standard-deviation", "NUM", "0.1", "Prior width of the log mean bias [model]"},
             {"init-ard-rel-unexplained-variance", "NUM", "0.1", "Initial relevance of the bias factors [model]"},
             {"num-gc-bins", "INT", "20", "GC content bins [model]"},
             {"gc-curve-standard-deviation", "NUM", "1.0", "Prior width of the GC curve [model]"},
             {"copy-number-posterior-expectation-mode", "MODE", "hybrid", "map, exact or hybrid"},
             {"active-class-padding-hybrid-mode", "INT", "50000", "Bases added around CNV-active intervals in hybrid mode [model]"},
             {"num-samples-copy-ratio-approx", "INT", "200", "Posterior samples for denoised copy ratios"},
             section("Copy-number priors"),
             {"p-alt", "NUM", "5e-4", "Prior probability of a non-reference copy number"},
             {"p-active", "NUM", "0.1", "Prior probability that an interval is CNV-active [model]"},
             {"cnv-coherence-length", "NUM", "10000", "Coherence length of CNV events, in bases"},
             {"class-coherence-length", "NUM", "10000", "Coherence length of CNV-active regions, in bases [model]"},
             {"max-copy-number", "INT", "5", "Highest copy number considered"}}};
        add_inference_options(t.options, false);
        return t;
    }();
    return tool;
}

inline const Tool& postprocess_tool() {
    static const Tool tool = {
        "PostprocessGermlineCNVCalls",
        "Writes one sample's intervals VCF, segments VCF and denoised copy ratios.",
        "--calls-shard-path DIR --model-shard-path DIR --contig-ploidy-calls DIR --sample-index N\n"
        "       --output-genotyped-intervals F --output-genotyped-segments F --output-denoised-copy-ratios F",
        {section("Input"),
         {"calls-shard-path", "DIR", "required", "The -calls directory of GermlineCNVCaller; repeat once per shard"},
         {"model-shard-path", "DIR", "required", "The matching -model directory; repeat once per shard"},
         {"contig-ploidy-calls", "DIR", "required", "The -calls directory of DetermineGermlineContigPloidy"},
         {"sample-index", "INT", "required", "Which SAMPLE_n to process"},
         section("Reference copy number"),
         {"autosomal-ref-copy-number", "INT", "2", "Reference copy number outside the allosomal contigs"},
         {"allosomal-contig", "NAME", nullptr, "Contig whose reference is the sample's ploidy; may be repeated"},
         section("Output"),
         {"output-genotyped-intervals", "FILE", "required", "VCF of every interval; .gz writes BGZF with a .tbi index"},
         {"output-genotyped-segments", "FILE", "required", "VCF of copy-number segments, with QSEC, a corrected QSE; .gz as above"},
         {"output-denoised-copy-ratios", "FILE", "required", "Table of denoised copy ratios"}}};
    return tool;
}

inline void print_common_options() {
    printf("\nCommon options\n"
           "  -h, --help                Show this help\n"
           "  --threads INT             CPU threads (default 8)\n"
           "  --device cpu|cuda         Where the CNV caller computes gradients (default GCNV_DEVICE, else cpu);\n"
           "                            cuda needs gcnv-torch-cuda\n"
           "  --block-size INT          Intervals per gradient block, 0 for all at once (default GCNV_BLOCK, else 0);\n"
           "                            smaller blocks use less memory\n"
           "  GCNV_RNG=numpy|native     (environment) Random numbers as GATK draws them (the default) or from the C++\n"
           "                            generators\n"
           "  --arguments_file FILE     Read more arguments from a file; the command line wins\n"
           "  --tmp-dir, --verbosity, -imr are accepted as in GATK and ignored.\n");
}

inline void print_help(const Tool& tool, const std::string& program) {
    printf("%s %s\n\n%s\n\nUsage: %s %s %s\n", program.c_str(), tool.name, tool.summary, program.c_str(), tool.name, tool.usage);
    for (auto& o : tool.options) {
        if (!o.name) {
            printf("\n%s\n", o.help);
            continue;
        }
        std::string left = o.short_name ? std::string(o.short_name) + ", " : "";
        left += std::string("--") + o.name + " " + o.value;
        std::string note = !o.fallback ? "" : std::string(o.fallback) == "required" ? " (required)" : " (default " + std::string(o.fallback) + ")";
        printf("  %s\n        %s%s\n", left.c_str(), o.help, note.c_str());
    }
    print_common_options();
}

inline void print_overview(const std::string& program) {
    printf("%s: GATK germline CNV tools in C++ with libtorch\n\nUsage: %s TOOL [arguments]\n\nTools, in pipeline order\n",
           program.c_str(), program.c_str());
    for (const Tool* t : {&filter_tool(), &ploidy_tool(), &caller_tool(), &postprocess_tool()})
        printf("  %-30s %.*s\n", t->name, int(std::string(t->summary).find('.') + 1), t->summary);
    printf("\nSelf-tests against gcnvkernel\n"
           "  %-30s Check the ploidy model\n"
           "  %-30s Check the CNV model (tests/data/denoising_reference.json)\n"
           "\n'%s TOOL --help' lists a tool's arguments. '%s --version' shows versions.\n",
           "CheckPloidy", "Check REFERENCE.json", program.c_str(), program.c_str());
}
