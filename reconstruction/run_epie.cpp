#include "experiment.hpp"
#include <H5Cpp.h>
#include <algorithm>
#include <iostream>
#include <iomanip>
#include <string_view>

namespace {
using namespace ptycho;
enum class OutputMode { fields, fields_and_history, history_only };

struct Options {
    OutputMode mode = OutputMode::fields;
    bool report_error = false, allow_new_plan = false;
    int fft_threads = 2;
    Path root = ".", output, orders, resume_from, wisdom_from;
    std::map<std::string, std::string> filters;
};

const char *usage =
    "run_epie acquisition-768 [--root PROJECT] [--results DIR] [--plan]\n"
    "run_epie --root PROJECT --output RUN_DIR --orders FILE --scan DATASET --window WINDOW\n"
    "  --object NAME --probe NAME --step 0.5|1.0 --order NAME [--fft-threads N] [--report-error]\n"
    "  [--history | --history-only] [--resume-from FIELD.h5 | --wisdom-from FIELD.h5]\n"
    "  [--allow-new-plan] allows legacy continuation when FFTW wisdom is missing.\n";

Options parse(int argc, char **argv) {
    Options op;
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        if (key == "--report-error") { op.report_error = true; continue; }
        if (key == "--allow-new-plan") { op.allow_new_plan = true; continue; }
        if (key == "--history" || key == "--history-only") {
            auto mode = key == "--history" ? OutputMode::fields_and_history : OutputMode::history_only;
            if (op.mode != OutputMode::fields && op.mode != mode)
                throw std::runtime_error("Choose either --history or --history-only");
            op.mode = mode;
            continue;
        }
        if (i+1 == argc) throw std::runtime_error("Missing value for " + key);
        std::string value = argv[++i];
        if (key == "--root") op.root = value;
        else if (key == "--output") op.output = value;
        else if (key == "--fft-threads") {
            size_t used = 0;
            op.fft_threads = std::stoi(value, &used);
            if (used != value.size() || op.fft_threads < 1) throw std::runtime_error("Invalid FFT thread count");
        }
        else if (key == "--orders") op.orders = value;
        else if (key == "--resume-from") op.resume_from = value;
        else if (key == "--wisdom-from") op.wisdom_from = value;
        else if (key == "--scan" || key == "--window" || key == "--object" || key == "--probe" ||
                 key == "--step" || key == "--order") op.filters[key] = value;
        else throw std::runtime_error("Unknown option: " + key);
    }
    if (!op.resume_from.empty() && !op.wisdom_from.empty())
        throw std::runtime_error("Choose either --resume-from or --wisdom-from");
    if (op.report_error && op.mode == OutputMode::history_only)
        throw std::runtime_error("--report-error requires saved fields");
    if (op.output.empty() || op.filters.size() != 6) throw std::runtime_error(usage);
    if (op.orders.empty()) op.orders = op.root / "datasets/scan_orders.h5";
    return op;
}

void run(const Options &op) {
    auto schedules = read_scan_orders(op.orders);
    const auto &f = op.filters;
    const auto &step = f.at("--step");
    if (step != "0.5" && step != "1.0") throw std::runtime_error("Unknown --step: " + step);
    experiment::Config cfg{f.at("--scan"), f.at("--window"), f.at("--object"), f.at("--probe"),
                           std::stod(step), std::stod(step), f.at("--order"), ""};
    for (auto key : {"--scan", "--window", "--object", "--probe"}) {
        const auto &value = f.at(key);
        if (value.empty() || value == "." || value == ".." || Path(value).filename() != value)
            throw std::runtime_error(std::string("Invalid ") + key);
    }
    experiment::Options options{op.root, op.output, op.resume_from, op.wisdom_from,
        op.fft_threads, op.mode != OutputMode::history_only, op.mode != OutputMode::fields,
        op.report_error, op.allow_new_plan};
    auto allowed = [](const std::string &v, std::initializer_list<std::string_view> choices) {
        return std::find(choices.begin(), choices.end(), v) != choices.end();
    };
    if (!allowed(cfg.dataset, {"9394", "9880", "cameraman"}) || !allowed(cfg.window, {"full", "448", "768"}) ||
        !allowed(cfg.probe, {"P0", "P0_D80_d36_z600_w50"})) throw std::runtime_error("Unknown scan, window or probe");
    auto [saved,error] = experiment::reconstruct(options, cfg, schedules.at(cfg.order));
    if (error) std::cout << "relative_amplitude_error " << std::setprecision(17) << *error << std::endl;
    std::cout << "Saved " << int(saved) << ", already complete " << int(!saved) << '\n';
}
}

int main(int argc, char **argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << usage;
        return 0;
    }
    try {
        H5::Exception::dontPrint();
        if (argc > 1 && std::string_view(argv[1]) == "acquisition-768")
            return experiment::batch_main(argc, argv);
        run(parse(argc, argv));
    } catch (const H5::Exception &e) {
        std::cerr << e.getDetailMsg() << '\n';
        return 1;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
