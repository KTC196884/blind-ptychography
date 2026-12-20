#include "experiment.hpp"
#include <H5Cpp.h>
#include <algorithm>
#include <iostream>

namespace experiment {
using namespace ptycho;

CheckpointResult reconstruct(const Options &op, const Config &cfg, const Orders &orders) {
    if (epie::exact_method() && cfg.object=="ones")
        throw std::runtime_error("Exact amplitude search excludes the all-ones initializer");
    if (cfg.window != "full" && cfg.window != "768")
        throw std::runtime_error("Expected full or 768 detector window");
    if (orders.empty() || orders.front().empty() || op.fft_threads < 1 ||
        !(epie::exact_method() ? cfg.alpha == 0 && cfg.beta == 0
                               : cfg.alpha > 0 && cfg.alpha < 2 && cfg.beta > 0 && cfg.beta < 2))
        throw std::runtime_error("Invalid sweep schedule, FFT thread count or ePIE gains");
    const epie::Parameters params{cfg.alpha, cfg.beta, op.fft_threads};
    const Path folder = op.project / "datasets" / cfg.dataset / cfg.window;
    const auto name = "sweep" + std::to_string(orders.size()) + ".h5";
    const auto field = op.output / name;
    const auto diagnostics = op.output / ("history_" + name);
    const bool cached = result_exists(field, params, orders);
    if (cached != result_exists(diagnostics, params, orders, true))
        throw std::runtime_error("Incomplete checkpoint pair: " + field.string());
    if (cached && !op.report_error) return {};

    std::optional<Measurements> owned;
    if (!op.shared) owned.emplace(read_measurements(folder / "measurements.h5"));
    const auto &m = op.shared ? *op.shared : *owned;
    auto error = [&](const epie::Field &obj, const epie::Field &probe) -> std::optional<double> {
        if (!op.report_error) return {};
        return relative_amplitude_error(obj, probe, m.positions, m.amplitudes,
                                       {m.mask.get(), m.mask_size}, m.beam_center_yx, op.fft_threads);
    };
    if (cached) return {false, error(read_field(field, "obj"), read_field(field, "probe"))};

    Orders previous;
    std::vector<epie::SweepHistory> history;
    const bool resume = !op.resume.empty();
    if (resume) {
        previous = read_checkpoint_orders(op.resume);
        if (previous.size() >= orders.size() || !std::equal(previous.begin(), previous.end(), orders.begin()))
            throw std::runtime_error("Checkpoint orders must be a strict prefix of the target orders");
        result_exists(op.resume, params, previous);
        const auto parent = op.resume.parent_path() / ("history_" + op.resume.filename().string());
        history = read_history(parent, params, previous);
    }
    const Path probe_folder = cfg.dataset == "cameraman" && cfg.probe == "P0_D80_d36_z600_w50"
        ? op.project / "datasets/9880" / cfg.window : folder;
    auto obj = resume ? read_field(op.resume, "obj") : read_field(folder / "objects.h5", "O0_" + cfg.object);
    auto probe = resume ? read_field(op.resume, "probe") : read_field(probe_folder / "probes.h5", cfg.probe);
    if (probe.height != m.height || probe.width != m.width || orders.front().size() != m.positions.size())
        throw std::runtime_error("Probe or scan order disagrees with measurement geometry");
    for (auto [y,x] : m.positions)
        if (!(y >= 0 && x >= 0 && y <= obj.height-m.height && x <= obj.width-m.width))
            throw std::runtime_error("Scan patch outside object");

    const auto source = resume ? op.resume : op.wisdom;
    std::optional<epie::FftwWisdom> wisdom;
    if (!source.empty() && !(resume && op.allow_new_plan &&
        !H5::H5File(source.string(), H5F_ACC_RDONLY).nameExists("fftw")))
        wisdom = read_fftw_wisdom(source);
    const epie::Frames frames{m.positions, m.amplitudes, {m.mask.get(), m.mask_size}, m.beam_center_yx};
    const auto remaining = std::span(orders).subspan(previous.size());
    std::vector<epie::SweepHistory> rows;
    auto plan = epie::reconstruct(obj, probe, frames, remaining, params,
                                  rows, wisdom ? &*wisdom : nullptr);
    for (auto &row : rows) {
        row.sweep += previous.size();
        history.push_back(std::move(row));
    }
    save_history(diagnostics, params, orders, history);
    try {
        save_result(field, params, orders, obj, probe, plan);
    } catch (...) {
        std::filesystem::remove(diagnostics);
        throw;
    }
    std::cout << "Saved fields and history " << field << std::endl;
    return {true, error(obj, probe)};
}
}
