// Double-precision bilinear ePIE. Standalone C++20; link fftw3_threads and fftw3.
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdlib>
#include <fftw3.h>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

// Keep the public input types and function declarations identical in both standalone files.
#ifndef PTYCHOGRAPHY_PUBLIC_TYPES_DEFINED
#define PTYCHOGRAPHY_PUBLIC_TYPES_DEFINED
namespace ptycho {
using Complex = std::complex<double>;
using std::size_t;

// Row-major complex image; returned images own their buffers.
struct Field {
    int height, width;
    std::vector<Complex> values;

    Complex &operator()(int row, int col) {
        return values[size_t(row) * width + col];
    }
    const Complex &operator()(int row, int col) const {
        return values[size_t(row) * width + col];
    }
};

struct Position {
    double y, x;
};

double relative_amplitude_error(const Field &object, const Field &probe,
                                std::span<const Position> positions,
                                std::span<const double> amplitudes, std::span<const bool> mask,
                                std::array<int, 2> beam_center_yx, int fft_threads = 4);
double symmetry_relative_amplitude_error(const Field &object, const Field &probe,
                                std::span<const Position> positions,
                                std::span<const double> amplitudes, std::span<const bool> mask,
                                std::array<int, 2> beam_center_yx, int fft_threads = 4);
} // namespace ptycho
namespace epie {
using ptycho::Complex;
using ptycho::Field;
using ptycho::Position;
using ptycho::relative_amplitude_error;
using ptycho::symmetry_relative_amplitude_error;
using std::size_t;
} // namespace epie
#endif

namespace epie {
struct FftwWisdom {
    std::string text;
    int threads;
    std::string version;
};

struct SweepHistory {
    size_t sweep; // One-based completed sweep.
    double loss, probe_gradient_norm, object_gradient_norm;
    // Full-field peak amplitudes at the same iterate as the gradients.
    double probe_max_abs = std::numeric_limits<double>::quiet_NaN();
    double object_max_abs = std::numeric_limits<double>::quiet_NaN();
};

namespace detail {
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
    void scatter(Field &object, int y, int x, Complex correction) {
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

    Workspace(int height, int width, int fft_threads, const FftwWisdom *saved = nullptr)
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
    Workspace(const Workspace &) = delete;

    void set_beam_center(std::array<int, 2> beam_center_yx) {
        auto [cy, cx] = beam_center_yx;
        if (beam_center_yx == cached_center_yx)
            return;
        // Detector (y, x) samples the unshifted FFT at (y - cy, x - cx) modulo (h, w).
        for (int y = 0; y < h; ++y) {
            int row = y - cy;
            int offset = (row < 0 ? row + h : row) * w;
            for (int x = 0; x < w; ++x) {
                int col = x - cx;
                detector_indices[y * w + x] = offset + (col < 0 ? col + w : col);
            }
        }
        cached_center_yx = beam_center_yx;
    }

  private:
    std::optional<std::array<int, 2>> cached_center_yx;
};
// Differentiate the full masked amplitude loss at one fixed (object, probe).
// Complex gradients encode the real and imaginary partial derivatives (no step-size factors).
struct HistoryWorkspace {
    Field object_gradient, probe_gradient;

    static Field buffer_like(const Field &field) {
        return {field.height, field.width, std::vector<Complex>(field.values.size())};
    }

    HistoryWorkspace(const Field &obj, const Field &probe)
        : object_gradient(buffer_like(obj)), probe_gradient(buffer_like(probe)) {}

    static double frobenius_norm(const Field &field) {
        double sum = 0;
        for (Complex z : field.values)
            sum += std::norm(z);
        return std::sqrt(sum);
    }

    static double max_abs(const Field &field) {
        double peak = 0;
        for (Complex z : field.values)
            peak = std::max(peak, std::abs(z));
        return peak;
    }

    SweepHistory evaluate(size_t sweep, Workspace &ws, const Field &obj, const Field &probe,
                          std::span<const Position> positions, std::span<const double> amplitudes,
                          std::span<const bool> mask) {
        std::fill(object_gradient.values.begin(), object_gradient.values.end(), Complex{});
        std::fill(probe_gradient.values.begin(), probe_gradient.values.end(), Complex{});
        double squared_residual = 0;
        for (size_t f = 0; f < positions.size(); ++f) {
            BilinearPatch sampler(positions[f]);
            for (int y = 0; y < ws.h; ++y)
                for (int x = 0; x < ws.w; ++x) {
                    const int k = y * ws.w + x;
                    ws.patch(y, x) = sampler.sample(obj, y, x);
                    ws.buffer[ws.shifted[k]] = ws.patch(y, x) * probe(y, x);
                }
            fftw_execute(ws.forward.get());
            const size_t offset = f * ws.n;
            const auto valid = mask.size() == size_t(ws.n) ? mask : mask.subspan(offset, ws.n);
            double frame_sum = 0;
            for (int k = 0; k < ws.n; ++k) {
                auto &b = ws.buffer[ws.detector_indices[k]];
                if (!valid[k]) {
                    b = 0;
                    continue;
                }
                const Complex field = b * ws.scale;
                const double mag = std::abs(field);
                const double residual = mag - amplitudes[offset + k];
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
        return {sweep, 0.5 * squared_residual, frobenius_norm(probe_gradient),
                frobenius_norm(object_gradient), max_abs(probe), max_abs(obj)};
    }
};
} // namespace detail

class Epie {
    int threads;
    std::unique_ptr<detail::Workspace> workspace;

  public:
    // The caller supplies at least one FFT thread.
    explicit Epie(int fft_threads = 4) : threads(fft_threads) {}

    // Optional before timing. Normal callers only need reconstruct().
    // Probe dimensions H and W must be positive, with H * W representable as an int.
    void prepare(const Field &probe, const FftwWisdom *saved = nullptr) {
        if (!saved && workspace && workspace->h == probe.height && workspace->w == probe.width)
            return;
        workspace = std::make_unique<detail::Workspace>(probe.height, probe.width, threads, saved);
    }

    const FftwWisdom &wisdom() const {
        if (!workspace) throw std::logic_error("Prepare the ePIE workspace before saving wisdom");
        return workspace->wisdom;
    }

    // Caller preconditions (unchecked):
    // Each field stores height * width complex values with finite real and imaginary parts.
    // The object may be all zero. The probe must contain at least one nonzero pixel.
    // For an H-by-W probe, the object must have at least H rows and W columns.
    // Each position (row, col) is a possibly fractional patch origin in object pixels:
    // 0 <= row <= obj.height - H and 0 <= col <= obj.width - W.
    // F = positions.size() is positive and fits in an int. Each scan_orders row is
    // a permutation of 0 through F - 1, with each frame occurring exactly once.
    // amplitudes stores sqrt(I) in F frames of H * W pixels. mask has H * W shared entries or
    // F * H * W per-frame entries. Amplitudes at valid pixels must be finite and >= 0.
    // Masked-out amplitudes are skipped.
    // beam_center_yx is an integer (y, x) with 0 <= y < H and 0 <= x < W.
    // Both step sizes must satisfy 0 < alpha < 2 and 0 < beta < 2.
    // If supplied, history is replaced with one entry per completed sweep, evaluated at its final O and P.
    std::pair<Field, Field> reconstruct(Field obj, Field probe,
                                        std::span<const Position> positions,
                                        std::span<const double> amplitudes,
                                        std::span<const bool> mask,
                                        const std::vector<std::vector<int>> &scan_orders,
                                        std::array<int, 2> beam_center_yx, double alpha, double beta,
                                        std::vector<SweepHistory> *history = nullptr) {
        prepare(probe);
        auto &ws = *workspace;
        ws.set_beam_center(beam_center_yx);
        const int h = ws.h, w = ws.w, n = ws.n;
        std::optional<detail::HistoryWorkspace> monitor;
        if (history) {
            if (!scan_orders.empty())
                monitor.emplace(obj, probe);
            history->reserve(scan_orders.size());
            history->clear();
        }
        for (const auto &order : scan_orders) {
            for (int f : order) {
                detail::BilinearPatch sampler(positions[f]);
                double lp = 0, lo = 0;
                for (int y = 0; y < h; ++y)
                    for (int x = 0; x < w; ++x) {
                        int k = y * w + x;
                        Complex v = sampler.sample(obj, y, x);
                        ws.patch(y, x) = v;
                        ws.buffer[ws.shifted[k]] = v * probe(y, x);
                        lp = std::max(lp, std::norm(probe(y, x)));
                        lo = std::max(lo, std::norm(v));
                    }
                fftw_execute(ws.forward.get());
                const auto *frame_amplitudes = amplitudes.data() + size_t(f) * n;
                const auto *valid = mask.data() + (mask.size() == size_t(n) ? 0 : size_t(f) * n);
                for (int k = 0; k < n; ++k) {
                    auto &b = ws.buffer[ws.detector_indices[k]];
                    if (!valid[k]) {
                        b = 0;
                        continue;
                    }
                    double target = frame_amplitudes[k];
                    Complex field = b * ws.scale;
                    double mag = std::abs(field);
                    b = target * (mag > 0 ? field / mag : Complex(1)) - field;
                }
                // ws.patch and probe(y, x) still hold the pre-update fields at this scan position.
                fftw_execute(ws.inverse.get());
                for (int y = 0; y < h; ++y)
                    for (int x = 0; x < w; ++x) {
                        int k = y * w + x;
                        Complex delta = ws.buffer[ws.shifted[k]] * ws.scale;
                        Complex correction =
                            lp > 0 ? (alpha / lp) * std::conj(probe(y, x)) * delta : Complex(0);
                        sampler.scatter(obj, y, x, correction);
                        if (lo > 0)
                            probe(y, x) += (beta / lo) * std::conj(ws.patch(y, x)) * delta;
                    }
            }
            if (history)
                history->push_back(monitor->evaluate(history->size() + 1, ws, obj, probe, positions, amplitudes, mask));
        }
        // Return both fields as computed. Callers can check their real and imaginary
        // parts for NaN or infinity if they need to detect numerical failure.
        return {std::move(obj), std::move(probe)};
    }
};
} // namespace epie
