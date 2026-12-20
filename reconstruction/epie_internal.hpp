#pragma once
#include "epie.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fftw3.h>
#include <memory>
#include <cstdio>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace epie::detail {
struct BilinearPatch {
    int top, left;
    std::array<double, 4> weights;

    explicit BilinearPatch(Position pos) : top(int(pos.y)), left(int(pos.x)) {
        const double fy = pos.y - top, fx = pos.x - left;
        weights = {(1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx};
    }

    Complex sample(const Field &object, int y, int x) const {
        const int row = top + y, col = left + x;
        Complex v = 0;
        if (weights[0])
            v += weights[0] * object(row, col);
        if (weights[1])
            v += weights[1] * object(row, col + 1);
        if (weights[2])
            v += weights[2] * object(row + 1, col);
        if (weights[3])
            v += weights[3] * object(row + 1, col + 1);
        return v;
    }
    void scatter(Field &object, int y, int x, Complex correction) const {
        const int row = top + y, col = left + x;
        if (weights[0])
            object(row, col) += weights[0] * correction;
        if (weights[1])
            object(row, col + 1) += weights[1] * correction;
        if (weights[2])
            object(row + 1, col) += weights[2] * correction;
        if (weights[3])
            object(row + 1, col + 1) += weights[3] * correction;
    }
};

struct Workspace {
    const int h, w, n;
    const double scale;
    Field patch;
    std::unique_ptr<Complex[], decltype(&fftw_free)> buffer;
    std::vector<int> shifted, detector_indices;
    using Plan = std::unique_ptr<fftw_plan_s, decltype(&fftw_destroy_plan)>;
    Plan forward{nullptr, fftw_destroy_plan}, inverse{nullptr, fftw_destroy_plan};
    FftwWisdom wisdom;

    Workspace(int height, int width, int fft_threads,
              std::array<int, 2> beam_center_yx, const FftwWisdom *saved)
        : h(height), w(width), n(h * w), scale(1 / std::sqrt(double(n))),
          patch{h, w, std::vector<Complex>(n)},
          buffer(static_cast<Complex *>(fftw_malloc(sizeof(Complex) * n)), fftw_free) {
        // Keep the FFTW SIMD alignment class stable across processes.
        static_assert(std::is_trivially_destructible_v<Complex>);
        if (!buffer) throw std::bad_alloc();
        std::uninitialized_value_construct_n(buffer.get(), n);
        detector_indices.resize(n);
        shifted.resize(n);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                int k = y * w + x;
                // Map a centered pixel to FFTW storage in either transform direction.
                shifted[k] = ((y + h - h / 2) % h) * w + (x + w - w / 2) % w;
            }
        auto [cy, cx] = beam_center_yx;
        // Detector (y, x) samples the unshifted FFT at (y - cy, x - cx) modulo (h, w).
        for (int y = 0; y < h; ++y) {
            int row = y - cy;
            int offset = (row < 0 ? row + h : row) * w;
            for (int x = 0; x < w; ++x) {
                int col = x - cx;
                detector_indices[y * w + x] = offset + (col < 0 ? col + w : col);
            }
        }
        if (!fftw_init_threads())
            throw std::runtime_error("Failed to initialize FFTW threads");
        fftw_plan_with_nthreads(fft_threads);
        unsigned flags = FFTW_MEASURE;
        if (saved) {
            if (saved->version != fftw_version || saved->threads != fft_threads)
                throw std::invalid_argument("Checkpoint FFTW version or thread count differs");
            // Only the checkpoint's wisdom may satisfy this request, even in a reused process.
            fftw_forget_wisdom();
            if (!fftw_import_wisdom_from_string(saved->text.c_str()))
                throw std::runtime_error("Cannot import checkpoint FFTW wisdom");
            flags |= FFTW_WISDOM_ONLY;
        }
        auto ptr = reinterpret_cast<fftw_complex *>(buffer.get());
        forward.reset(fftw_plan_dft_2d(h, w, ptr, ptr, FFTW_FORWARD, flags));
        inverse.reset(fftw_plan_dft_2d(h, w, ptr, ptr, FFTW_BACKWARD, flags));
        if (!forward || !inverse)
            throw std::runtime_error("Cannot create both FFTW plans with the requested planning flags");
        // Capture now: the process-global wisdom can change when other workspaces plan later.
        std::unique_ptr<char, decltype(&std::free)> text(fftw_export_wisdom_to_string(), std::free);
        if (!text) throw std::runtime_error("Cannot export FFTW wisdom");
        wisdom = {text.get(), fft_threads, fftw_version};
    }
};

struct HistoryWorkspace {
    Field object_gradient, probe_gradient;
};

inline Field buffer_like(const Field &field) {
    return {field.height, field.width, std::vector<Complex>(field.values.size())};
}

inline double norm_sq(const Field &field) {
    double sum = 0;
    for (const Complex &z : field.values)
        sum += std::norm(z);
    return sum;
}

inline double max_abs(const Field &field) {
    double peak = 0;
    for (const Complex &z : field.values)
        peak = std::max(peak, std::abs(z));
    return peak;
}

// Differentiate the full masked amplitude loss with O and P fixed after a sweep.
// The gradient norms exclude ePIE step sizes and peak normalization.
inline SweepHistory evaluate_history(size_t sweep, Workspace &ws, HistoryWorkspace &gradients,
                              const Field &obj, const Field &probe, const Frames &frames) {
    auto &[object_gradient, probe_gradient] = gradients;
    std::fill(object_gradient.values.begin(), object_gradient.values.end(), Complex{});
    std::fill(probe_gradient.values.begin(), probe_gradient.values.end(), Complex{});
    double squared_residual = 0;
    for (size_t f = 0; f < frames.positions.size(); ++f) {
        BilinearPatch sampler(frames.positions[f]);
        for (int y = 0; y < ws.h; ++y)
            for (int x = 0; x < ws.w; ++x) {
                const int k = y * ws.w + x;
                ws.patch(y, x) = sampler.sample(obj, y, x);
                ws.buffer[ws.shifted[k]] = ws.patch(y, x) * probe(y, x);
            }
        fftw_execute(ws.forward.get());
        const size_t offset = f * ws.n;
        const auto valid = frames.mask.size() == size_t(ws.n) ? frames.mask : frames.mask.subspan(offset, ws.n);
        double frame_sum = 0;
        for (int k = 0; k < ws.n; ++k) {
            auto &b = ws.buffer[ws.detector_indices[k]];
            if (!valid[k]) {
                b = 0;
                continue;
            }
            const Complex field = b * ws.scale;
            const double mag = std::abs(field);
            const double residual = mag - frames.amplitudes[offset + k];
            frame_sum += residual * residual;
            // Match the update's choice of phase zero at zero predicted amplitude.
            b = residual * (mag > 0 ? field / mag : Complex(1));
        }
        squared_residual += frame_sum;
        fftw_execute(ws.inverse.get());
        for (int y = 0; y < ws.h; ++y)
            for (int x = 0; x < ws.w; ++x) {
                const Complex g = ws.buffer[ws.shifted[y * ws.w + x]] * ws.scale;
                sampler.scatter(object_gradient, y, x, std::conj(probe(y, x)) * g);
                probe_gradient(y, x) += std::conj(ws.patch(y, x)) * g;
            }
    }
    return {sweep, 0.5 * squared_residual, std::sqrt(norm_sq(probe_gradient)),
            std::sqrt(norm_sq(object_gradient)), max_abs(probe), max_abs(obj)};
}

struct Peaks { double probe_sq, patch_sq; };

inline Peaks project(Workspace &ws, const Field &obj, const Field &probe,
                     const BilinearPatch &sampler, const Frames &frames, int f,
                     Complex *prediction = nullptr) {
    const int h = ws.h, w = ws.w, n = ws.n;
    double probe_peak_sq = 0, patch_peak_sq = 0;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            int k = y * w + x;
            Complex v = sampler.sample(obj, y, x);
            ws.patch(y, x) = v;
            ws.buffer[ws.shifted[k]] = v * probe(y, x);
            probe_peak_sq = std::max(probe_peak_sq, std::norm(probe(y, x)));
            patch_peak_sq = std::max(patch_peak_sq, std::norm(v));
        }
    fftw_execute(ws.forward.get());
    const auto *frame_amplitudes = frames.amplitudes.data() + size_t(f) * n;
    const auto *valid = frames.mask.data() + (frames.mask.size() == size_t(n) ? 0 : size_t(f) * n);
    for (int k = 0; k < n; ++k) {
        auto &b = ws.buffer[ws.detector_indices[k]];
        if (!valid[k]) {
            b = 0;
            if (prediction) prediction[k] = 0;
            continue;
        }
        double target = frame_amplitudes[k];
        Complex field = b * ws.scale;
        double mag = std::abs(field);
        const Complex phase = mag > 0 ? field / mag : Complex(1);
        b = target * phase - field;
        if (prediction) prediction[k] = field;
    }
    fftw_execute(ws.inverse.get());
    return {probe_peak_sq, patch_peak_sq};
}

// No diagnostics-free path. Each row describes the final pair after a full pass.
template<class Kernel>
FftwWisdom solve(Field &obj, Field &probe, const Frames &frames,
                 std::span<const std::vector<int>> orders, Parameters params,
                 std::vector<SweepHistory> &history, const FftwWisdom *saved, Kernel &update) {
    Workspace ws(probe.height, probe.width, saved ? saved->threads : params.fft_threads,
                 frames.beam_center_yx, saved);
    history.clear();
    history.reserve(orders.size());
    HistoryWorkspace gradients{buffer_like(obj), buffer_like(probe)};
    for (const auto &order : orders) {
        std::vector<double> alpha, beta, gaps, evaluations, displacement_sq;
        decltype(SweepHistory::regions) regions;
        alpha.reserve(order.size());
        beta.reserve(order.size());
        for (int f : order) {
            auto step = update(obj, probe, ws, frames, f, params);
            if constexpr (requires { step.relative_gap; }) {
                alpha.push_back(step.alpha);
                beta.push_back(step.beta);
                gaps.push_back(step.relative_gap);
                evaluations.push_back(step.evaluations);
                displacement_sq.push_back(step.displacement_sq);
                regions.push_back(std::move(step.regions));
            } else {
                alpha.push_back(step.first);
                beta.push_back(step.second);
            }
        }
        auto row = evaluate_history(history.size()+1, ws, gradients, obj, probe, frames);
        row.alpha = std::move(alpha);
        row.beta = std::move(beta);
        row.relative_gap = std::move(gaps);
        row.evaluations = std::move(evaluations);
        row.displacement_sq = std::move(displacement_sq);
        row.regions = std::move(regions);
        history.push_back(std::move(row));
        std::fprintf(stderr, "Completed sweep %zu/%zu, loss %.10g\n",
                     history.size(), orders.size(), history.back().loss);
    }
    return std::move(ws.wisdom);
}
} // namespace epie::detail
