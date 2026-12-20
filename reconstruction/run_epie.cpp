#include "experiment.hpp"
#include <H5Cpp.h>
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <iomanip>
#include <string_view>

namespace {
using namespace ptycho;
struct Options {
    bool report_error = false, allow_new_plan = false;
    int fft_threads = 2;
    Path root = ".", output, orders, resume_from, wisdom_from;
    std::map<std::string, std::string> filters;
};

std::string usage() {
    const bool exact = epie::exact_method();
    const std::string command = exact ? "run_exact_epie" : "run_epie";
    return (exact ? std::string{} : command + " compare-768 [--through 10|40|100] [--object NAME] [--root PROJECT] [--results DIR] [--plan]\n")
        + command + " collect\n"
        + command + " --root PROJECT --output RUN_DIR --orders FILE --scan DATASET --window WINDOW\n"
        "  --object NAME --probe NAME" + (exact ? "" : " --step 0.5|1.0") +
        " --order NAME [--fft-threads N] [--report-error]\n"
        "  [--resume-from FIELD.h5 | --wisdom-from FIELD.h5] [--allow-new-plan]\n"
        "  Fields, sweep history and per-frame gains are always saved.\n"
        + (exact ? "  Minimize frame amplitude loss over nonnegative steps (alpha for P, beta for O). Excludes ones.\n  Break numerical ties by minimum relative displacement.\n" : "");
}

Options parse(int argc, char **argv) {
    Options op;
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        if (key == "--report-error") { op.report_error = true; continue; }
        if (key == "--allow-new-plan") { op.allow_new_plan = true; continue; }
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
    if (epie::exact_method() == op.filters.contains("--step"))
        throw std::runtime_error("Only the fixed solver requires --step");
    if (op.output.empty() || op.filters.size() != (epie::exact_method() ? 5 : 6))
        throw std::runtime_error(usage());
    if (op.orders.empty()) op.orders = op.root / "datasets/scan_orders.h5";
    return op;
}

void run(const Options &op) {
    auto schedules = read_scan_orders(op.orders);
    const auto &f = op.filters;
    const std::string step = epie::exact_method() ? "0" : f.at("--step");
    if (!epie::exact_method() && step != "0.5" && step != "1.0") throw std::runtime_error("Unknown --step: " + step);
    experiment::Config cfg{f.at("--scan"), f.at("--window"), f.at("--object"), f.at("--probe"),
                           std::stod(step), std::stod(step), f.at("--order"), ""};
    for (auto key : {"--scan", "--window", "--object", "--probe"}) {
        const auto &value = f.at(key);
        if (value.empty() || value == "." || value == ".." || Path(value).filename() != value)
            throw std::runtime_error(std::string("Invalid ") + key);
    }
    experiment::Options options{op.root, op.output, op.resume_from, op.wisdom_from,
        op.fft_threads, op.report_error, op.allow_new_plan};
    auto allowed = [](const std::string &v, std::initializer_list<std::string_view> choices) {
        return std::find(choices.begin(), choices.end(), v) != choices.end();
    };
    if (!allowed(cfg.dataset, {"9394", "9880", "cameraman"}) || !allowed(cfg.window, {"full", "768"}) ||
        !allowed(cfg.probe, {"P0", "P0_D80_d36_z600_w50"})) throw std::runtime_error("Unknown scan, window or probe");
    auto [saved,error] = experiment::reconstruct(options, cfg, schedules.at(cfg.order));
    if (error) std::cout << "relative_amplitude_error " << std::setprecision(17) << *error << std::endl;
    std::cout << "Saved " << int(saved) << ", already complete " << int(!saved) << '\n';
}
}

int main(int argc, char **argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << usage();
        return 0;
    }
    try {
        // Keep idle pixel threads from competing with FFTW. Honour shell overrides.
        if (!epie::exact_method() && setenv("OMP_WAIT_POLICY", "PASSIVE", 0) != 0)
            throw std::runtime_error("Cannot set the OpenMP wait policy");
        H5::Exception::dontPrint();
        if (argc == 2 && std::string_view(argv[1]) == "collect") {
            experiment::collect(experiment::results_root());
            return 0;
        }
        if (argc > 1 && std::string_view(argv[1]) == "compare-768") {
            if (epie::exact_method()) throw std::runtime_error("compare-768 is available only for fixed ePIE");
            return experiment::batch_main(argc, argv);
        }
        run(parse(argc, argv));
    } catch (const H5::Exception &e) {
        std::cerr << e.getDetailMsg() << '\n';
        return 1;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
