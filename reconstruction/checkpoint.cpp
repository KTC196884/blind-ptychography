#include "experiment.hpp"
#include <H5Cpp.h>
#include <algorithm>
#include <iostream>

namespace experiment {
using namespace ptycho;

CheckpointResult reconstruct(const Options &op, const Config &cfg, const Orders &orders) {
    if (orders.empty() || orders.front().empty() || op.fft_threads < 1 ||
        !(cfg.alpha > 0 && cfg.alpha < 2 && cfg.beta > 0 && cfg.beta < 2))
        throw std::runtime_error("Invalid sweep schedule, FFT thread count or ePIE gains");
    const Path folder = op.project / "datasets" / cfg.dataset / cfg.window;
    const auto name = "sweep" + std::to_string(orders.size()) + ".h5";
    const auto field = op.output / name;
    const auto diagnostics = op.output / ("history_" + name);
    const bool save_fields = op.fields && !result_exists(field, cfg.alpha, cfg.beta, orders);
    const bool save_rows = op.history && !result_exists(diagnostics, cfg.alpha, cfg.beta, orders, true);
    if (!save_fields && !save_rows && !op.report_error) return {};

    const auto m = read_measurements(folder / "measurements.h5");
    auto error = [&](const epie::Field &obj, const epie::Field &probe) -> std::optional<double> {
        if (!op.report_error) return {};
        return relative_amplitude_error(obj, probe, m.positions, m.amplitudes,
                                       {m.mask.get(), m.mask_size}, m.beam_center_yx, op.fft_threads);
    };
    if (!save_fields && !save_rows) return {false, error(read_field(field, "obj"), read_field(field, "probe"))};

    Orders previous;
    std::vector<epie::SweepHistory> history;
    const bool resume = !op.resume.empty();
    if (resume) {
        previous = read_checkpoint_orders(op.resume);
        if (previous.size() >= orders.size() || !std::equal(previous.begin(), previous.end(), orders.begin()))
            throw std::runtime_error("Checkpoint orders must be a strict prefix of the target orders");
        result_exists(op.resume, cfg.alpha, cfg.beta, previous);
        if (save_rows)
            history = read_history(op.resume.parent_path() / ("history_" + op.resume.filename().string()),
                                   cfg.alpha, cfg.beta, previous);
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
    const epie::Parameters params{cfg.alpha, cfg.beta, op.fft_threads};
    const auto remaining = std::span(orders).subspan(previous.size());
    std::vector<epie::SweepHistory> rows;
    auto plan = epie::reconstruct(obj, probe, frames, remaining, params,
                                  save_rows ? &rows : nullptr, wisdom ? &*wisdom : nullptr);
    if (save_fields) {
        save_result(field, cfg.alpha, cfg.beta, orders, obj, probe, plan);
        std::cout << "Saved " << field << std::endl;
    }
    if (save_rows) {
        for (auto row : rows) {
            row.sweep += previous.size();
            history.push_back(row);
        }
        save_history(diagnostics, cfg.alpha, cfg.beta, orders, history);
        std::cout << "Saved " << diagnostics << std::endl;
    }
    return {true, error(obj, probe)};
}
}
