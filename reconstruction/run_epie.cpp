#include "hdf5_io.hpp"
#include <H5Cpp.h>
#include <iostream>
#include <iomanip>
#include <sstream>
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

std::vector<std::string> select(const Options &op, const std::string &key, std::vector<std::string> choices) {
    auto it = op.filters.find(key);
    if (it == op.filters.end()) return choices;
    if (std::find(choices.begin(), choices.end(), it->second) == choices.end())
        throw std::runtime_error("Unknown " + key + " value: " + it->second);
    return {it->second};
}

struct Counts {
    size_t saved = 0, skipped = 0;
};

void run_initial_fields(epie::Epie &solver, const Path &folder, const Options &op,
                        const std::string &obj, const Path &probe_file, const std::string &probe,
                        const std::vector<std::string> &steps, const std::vector<std::string> &orders,
                        const std::map<std::string, Orders> &schedules,
                        std::optional<Measurements> &measurements, Counts &counts) {
    std::optional<epie::Field> O0, P0;
    for (const auto &step : steps) {
        double gain = std::stod(step);
        for (const auto &order : orders) {
            const auto &table = schedules.at(order);
            std::ostringstream filename;
            filename << "sweep_" << std::setfill('0') << std::setw(4) << table.size() << ".h5";
            const auto field_path = op.output / filename.str();
            const auto history_path = op.output / ("history_" + filename.str());
            const bool need_fields = op.mode != OutputMode::history_only &&
                                     !result_exists(field_path, gain, gain, table);
            const bool need_history = op.mode != OutputMode::fields &&
                                      !result_exists(history_path, gain, gain, table, true);
            auto report = [&](const epie::Field &O, const epie::Field &P) {
                if (!measurements) measurements = read_measurements(folder / "measurements.h5");
                const auto &m = *measurements;
                const double error = relative_amplitude_error(O, P, m.positions, m.amplitudes,
                    {m.mask.get(), m.mask_size}, m.beam_center_yx, op.fft_threads);
                std::cout << "relative_amplitude_error " << std::setprecision(17) << error << std::endl;
            };
            if (!need_fields && !need_history) {
                if (op.report_error) report(read_field(field_path, "obj"), read_field(field_path, "probe"));
                ++counts.skipped;
                continue;
            }
            if (!measurements) measurements = read_measurements(folder / "measurements.h5");
            const auto &m = *measurements;
            const bool resume = !op.resume_from.empty();
            const bool replay = resume || !op.wisdom_from.empty();
            const auto checkpoint = resume ? op.resume_from : op.wisdom_from;
            Orders previous;
            if (resume) {
                previous = read_checkpoint_orders(checkpoint);
                if (previous.size() >= table.size() ||
                    !std::equal(previous.begin(), previous.end(), table.begin()))
                    throw std::runtime_error("Checkpoint orders must be a strict prefix of the target orders");
                result_exists(checkpoint, gain, gain, previous);
                O0 = read_field(checkpoint, "obj");
                P0 = read_field(checkpoint, "probe");
            } else if (!O0) {
                O0 = read_field(folder / "objects.h5", "O0_" + obj);
                P0 = read_field(probe_file, probe);
            }
            if (P0->height != m.height || P0->width != m.width)
                throw std::runtime_error("Probe and measurement dimensions disagree");
            for (auto [y,x] : m.positions)
                if (!(y >= 0 && x >= 0 && y <= O0->height-m.height && x <= O0->width-m.width))
                    throw std::runtime_error("Scan patch outside object");
            if (table.front().size() != m.positions.size())
                throw std::runtime_error("Scan order and frame count disagree");

            std::optional<epie::Epie> restored;
            if (replay && !(resume && op.allow_new_plan &&
                    !H5::H5File(checkpoint.string(), H5F_ACC_RDONLY).nameExists("fftw"))) {
                auto wisdom = read_fftw_wisdom(checkpoint);
                restored.emplace(wisdom.threads).prepare(*P0, &wisdom);
            }
            auto &active = restored ? *restored : solver;
            std::vector<epie::SweepHistory> history, new_rows;
            if (resume && need_history)
                history = read_history(checkpoint.parent_path() / ("history_" + checkpoint.filename().string()), gain, gain, previous);
            Orders remaining;
            if (resume) remaining.assign(table.begin() + previous.size(), table.end());
            auto [O,P] = active.reconstruct(std::move(*O0), std::move(*P0), m.positions, m.amplitudes,
                {m.mask.get(), m.mask_size}, resume ? remaining : table, m.beam_center_yx,
                gain, gain, need_history ? &new_rows : nullptr);
            if (need_fields) {
                save_result(field_path, gain, gain, table, O, P, active.wisdom());
                std::cout << "Saved " << field_path << std::endl;
            }
            if (op.report_error) report(O, P);
            if (need_history) {
                for (auto row : new_rows) {
                    row.sweep += previous.size();
                    history.push_back(row);
                }
                save_history(history_path, gain, gain, table, history);
                std::cout << "Saved " << history_path << std::endl;
            }
            O0.reset();
            P0.reset();
            ++counts.saved;
        }
    }
}

void run(const Options &op) {
    auto schedules = read_scan_orders(op.orders);
    std::vector<std::string> names;
    for (const auto &[name, orders] : schedules) names.push_back(name);
    auto orders = select(op, "--order", names);
    auto probes = select(op, "--probe", {"P0","P0_D80_d36_z600_w50"});
    auto steps = select(op, "--step", {"0.5","1.0"});
    auto windows = select(op, "--window", {"448","768","full"});
    epie::Epie solver(op.fft_threads);
    Counts counts;
    for (const auto &scan : select(op, "--scan", {"9880","9394","cameraman"})) {
        for (const auto &window : windows) {
            auto folder = op.root / "datasets" / scan / window;
            H5::H5File object_file((folder / "objects.h5").string(), H5F_ACC_RDONLY);
            std::vector<std::string> object_names;
            for (hsize_t i = 0; i < object_file.getNumObjs(); ++i) {
                auto key = object_file.getObjnameByIdx(i);
                if (key.starts_with("O0_") && object_file.getObjTypeByIdx(i) == H5G_DATASET)
                    object_names.push_back(key.substr(3));
            }
            auto objects = select(op, "--object", object_names);
            std::optional<Measurements> measurements;
            for (const auto &obj : objects) {
                for (const auto &probe : probes) {
                    // Cameraman uses the 9880 grid in each window and shares its Gaussian initial probe.
                    auto probe_folder = scan == "cameraman" && probe == "P0_D80_d36_z600_w50"
                        ? op.root / "datasets/9880" / window : folder;
                    run_initial_fields(solver, folder, op,
                                       obj, probe_folder / "probes.h5", probe, steps, orders, schedules, measurements, counts);
                }
            }
        }
    }
    std::cout << "Saved " << counts.saved << ", already complete " << counts.skipped << '\n';
}
}

int main(int argc, char **argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << usage;
        return 0;
    }
    try {
        H5::Exception::dontPrint();
        run(parse(argc, argv));
    } catch (const H5::Exception &e) {
        std::cerr << e.getDetailMsg() << '\n';
        return 1;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
