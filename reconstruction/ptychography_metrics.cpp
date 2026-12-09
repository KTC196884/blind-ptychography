#include <algorithm>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <fftw3.h>
#include <span>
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

namespace ptycho {
// Divide the residual norm by the geometric mean of the two signal norms.
// IEEE division gives +infinity for one zero norm and NaN for two zero norms.
static double symmetric_relative_l2(double squared_error, double lhs_energy, double rhs_energy) {
    const double denominator = std::sqrt(std::sqrt(lhs_energy)) * std::sqrt(std::sqrt(rhs_energy));
    return std::sqrt(squared_error) / denominator;
}

namespace amplitude_detail {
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
};

struct Workspace {
    const int h, w, n;
    const double scale;
    std::vector<Complex> buffer;
    std::vector<int> shifted, detector_indices;
    fftw_plan forward;

    Workspace(int height, int width, std::array<int, 2> beam_center_yx, int fft_threads)
        : h(height), w(width), n(h * w), scale(1 / std::sqrt(double(n))),
          buffer(n), shifted(n), detector_indices(n) {
        auto [cy, cx] = beam_center_yx;
        for (int y = 0; y < h; ++y) {
            int row = y - cy;
            int offset = (row < 0 ? row + h : row) * w;
            for (int x = 0; x < w; ++x) {
                int k = y * w + x;
                shifted[k] = ((y + h - h / 2) % h) * w + (x + w - w / 2) % w;
                int col = x - cx;
                detector_indices[k] = offset + (col < 0 ? col + w : col);
            }
        }
        fftw_init_threads();
        fftw_plan_with_nthreads(fft_threads);
        auto ptr = reinterpret_cast<fftw_complex *>(buffer.data());
        forward = fftw_plan_dft_2d(h, w, ptr, ptr, FFTW_FORWARD, FFTW_MEASURE);
    }
    Workspace(const Workspace &) = delete;
    ~Workspace() { fftw_destroy_plan(forward); }
};

// Both residuals pool valid pixels across frames and use the same forward model.
enum class ErrorMeasure { relative_l2, symmetry_relative_l2, absolute_l2 };

template<ErrorMeasure measure, class Predicted>
double diffraction_error(const Field &object, const Field &probe, std::span<const Position> positions,
                         std::span<const double> measurements, std::span<const bool> mask,
                         std::array<int, 2> beam_center_yx, int fft_threads, Predicted predict) {
    Workspace ws(probe.height, probe.width, beam_center_yx, fft_threads);
    double loss = 0, measured_energy = 0, predicted_energy = 0;
    for (size_t f = 0; f < positions.size(); ++f) {
        BilinearPatch patch(positions[f]);
        for (int y = 0; y < ws.h; ++y)
            for (int x = 0; x < ws.w; ++x) {
                const int k = y * ws.w + x;
                ws.buffer[ws.shifted[k]] = patch.sample(object, y, x) * probe(y, x);
            }
        fftw_execute(ws.forward);
        const size_t offset = f * ws.n;
        const auto valid = mask.size() == size_t(ws.n) ? mask : mask.subspan(offset, ws.n);
        double frame_loss = 0, frame_measured_energy = 0, frame_predicted_energy = 0;
        for (int k = 0; k < ws.n; ++k) {
            if (!valid[k])
                continue;
            const double measured = measurements[offset + k];
            const double predicted = predict(ws.buffer[ws.detector_indices[k]] * ws.scale);
            const double residual = predicted - measured;
            frame_loss += residual * residual;
            if constexpr (measure != ErrorMeasure::absolute_l2)
                frame_measured_energy += measured * measured;
            if constexpr (measure == ErrorMeasure::symmetry_relative_l2)
                frame_predicted_energy += predicted * predicted;
        }
        loss += frame_loss;
        measured_energy += frame_measured_energy;
        predicted_energy += frame_predicted_energy;
    }
    if constexpr (measure == ErrorMeasure::relative_l2)
        return std::sqrt(loss) / std::sqrt(measured_energy);
    if constexpr (measure == ErrorMeasure::symmetry_relative_l2)
        return symmetric_relative_l2(loss, measured_energy, predicted_energy);
    return std::sqrt(loss);
}
} // namespace amplitude_detail

// Reference normalization uses the measured norm over all valid samples.
double relative_amplitude_error(const Field &object, const Field &probe,
                                std::span<const Position> positions,
                                std::span<const double> amplitudes, std::span<const bool> mask,
                                std::array<int, 2> beam_center_yx, int fft_threads) {
    return amplitude_detail::diffraction_error<amplitude_detail::ErrorMeasure::relative_l2>(
        object, probe, positions, amplitudes, mask,
        beam_center_yx, fft_threads, [](Complex field) { return std::abs(field); });
}

// Supply measured intensities I on the same normalization as the forward model.
double relative_intensity_error(const Field &object, const Field &probe,
                                std::span<const Position> positions,
                                std::span<const double> intensities, std::span<const bool> mask,
                                std::array<int, 2> beam_center_yx, int fft_threads = 4) {
    return amplitude_detail::diffraction_error<amplitude_detail::ErrorMeasure::relative_l2>(
        object, probe, positions, intensities, mask,
        beam_center_yx, fft_threads, [](Complex field) { return std::norm(field); });
}

// Symmetric normalization uses the geometric mean of the predicted and measured norms.
double symmetry_relative_amplitude_error(const Field &object, const Field &probe,
                                std::span<const Position> positions,
                                std::span<const double> amplitudes, std::span<const bool> mask,
                                std::array<int, 2> beam_center_yx, int fft_threads) {
    return amplitude_detail::diffraction_error<amplitude_detail::ErrorMeasure::symmetry_relative_l2>(
        object, probe, positions, amplitudes, mask,
        beam_center_yx, fft_threads, [](Complex field) { return std::abs(field); });
}

double symmetry_relative_intensity_error(const Field &object, const Field &probe,
                                std::span<const Position> positions,
                                std::span<const double> intensities, std::span<const bool> mask,
                                std::array<int, 2> beam_center_yx, int fft_threads = 4) {
    return amplitude_detail::diffraction_error<amplitude_detail::ErrorMeasure::symmetry_relative_l2>(
        object, probe, positions, intensities, mask,
        beam_center_yx, fft_threads, [](Complex field) { return std::norm(field); });
}

// Absolute L2 norm pooled over valid detector samples; an empty selection has norm zero.
double absolute_amplitude_error(const Field &object, const Field &probe,
                                std::span<const Position> positions,
                                std::span<const double> amplitudes, std::span<const bool> mask,
                                std::array<int, 2> beam_center_yx, int fft_threads = 4) {
    return amplitude_detail::diffraction_error<amplitude_detail::ErrorMeasure::absolute_l2>(
        object, probe, positions, amplitudes, mask,
        beam_center_yx, fft_threads, [](Complex field) { return std::abs(field); });
}

double absolute_intensity_error(const Field &object, const Field &probe,
                                std::span<const Position> positions,
                                std::span<const double> intensities, std::span<const bool> mask,
                                std::array<int, 2> beam_center_yx, int fft_threads = 4) {
    return amplitude_detail::diffraction_error<amplitude_detail::ErrorMeasure::absolute_l2>(
        object, probe, positions, intensities, mask,
        beam_center_yx, fft_threads, [](Complex field) { return std::norm(field); });
}
} // namespace ptycho

// Align the second reconstruction to the first on the same pixel grid.
// Coordinates start at (0,0) in each field; slopes are in radians per pixel.
namespace ptycho {
struct ReconstructionComparison {
    // Unprefixed errors use the reference norm; each relative pair error is the RMS of its two fields.
    double object_error, probe_error, pair_error;
    double scale, object_phase, probe_phase;
    std::array<double, 2> ramp_yx;
    // Relative L2 difference in |O|^2 after the joint fit, using the object mask.
    double object_intensity_error;
    // Relative L2 difference in |P|^2 over the full probe after the same joint fit.
    double illumination_intensity_error;
    // Same aligned residuals divided by the geometric mean of aligned and reference norms.
    double symmetry_object_error, symmetry_probe_error, symmetry_pair_error;
    double symmetry_object_intensity_error, symmetry_illumination_intensity_error;
    // Unnormalized L2 norms after the same fit. The pair concatenates both residual fields.
    double absolute_object_error, absolute_probe_error, absolute_pair_error;
    double absolute_object_intensity_error, absolute_illumination_intensity_error;
};

namespace alignment_detail {
using Point = std::array<double, 2>;
constexpr double tau = 2 * std::numbers::pi;
struct CrossField {
    int h, w;
    std::vector<Complex> cross;
    double ref_norm, norm_ratio, norm_product;

    CrossField(const Field &ref, const Field &other, std::span<const bool> mask)
        : h(ref.height), w(ref.width) {
        if (h <= 0 || w <= 0 || other.height != h || other.width != w ||
            ref.values.size() != size_t(h) * w || ref.values.size() != other.values.size() ||
            (!mask.empty() && mask.size() != ref.values.size()))
            throw std::invalid_argument("Incompatible reconstruction dimensions or object mask");
        cross.resize(ref.values.size());
        double reference_energy = 0, energy = 0;
        for (size_t i = 0; i < cross.size(); ++i) {
            if (!mask.empty() && !mask[i])
                continue;
            cross[i] = std::conj(ref.values[i]) * other.values[i];
            reference_energy += std::norm(ref.values[i]);
            energy += std::norm(other.values[i]);
        }
        if (!(reference_energy > 0 && std::isfinite(reference_energy) &&
              energy > 0 && std::isfinite(energy)))
            throw std::invalid_argument(
                "Comparison requires finite, nonzero energies on the selected pixels");
        ref_norm = std::sqrt(reference_energy);
        const double other_norm = std::sqrt(energy);
        norm_ratio = other_norm / ref_norm;
        norm_product = other_norm * ref_norm;
        for (auto &z : cross)
            z /= norm_product;
    }
};

std::vector<double> spectrum(const CrossField &f, int h, int w, int direction) {
    std::vector<Complex> grid(size_t(h) * w);
    for (int y = 0; y < f.h; ++y)
        std::copy_n(f.cross.data() + size_t(y) * f.w, f.w, grid.data() + size_t(y) * w);
    auto ptr = reinterpret_cast<fftw_complex *>(grid.data());
    auto plan = fftw_plan_dft_2d(h, w, ptr, ptr, direction, FFTW_ESTIMATE);
    if (!plan)
        throw std::runtime_error("Cannot plan alignment FFT");
    fftw_execute(plan);
    fftw_destroy_plan(plan);
    std::vector<double> mag(grid.size());
    std::transform(grid.begin(), grid.end(), mag.begin(), [](Complex z) { return std::abs(z); });
    return mag;
}

struct Correlation {
    Complex value;
    Point gradient;
};
Correlation correlation(const CrossField &f, Point k, Point bin) {
    std::vector<Complex> xs(f.w);
    for (int x = 0; x < f.w; ++x)
        xs[x] = std::polar(1., x * k[1]);
    Complex sum{}, dy{}, dx{};
    for (int y = 0; y < f.h; ++y) {
        Complex row{}, moment{};
        for (int x = 0; x < f.w; ++x) {
            Complex z = f.cross[size_t(y) * f.w + x] * xs[x];
            row += z;
            moment += double(x) * z;
        }
        Complex phase = std::polar(1., y * k[0]);
        sum += row * phase;
        dy += (double(y) * row) * phase;
        dx += moment * phase;
    }
    auto phase = std::abs(sum) ? std::conj(sum) / std::abs(sum) : Complex{};
    return {sum, {-bin[0] * std::imag(dy * phase), -bin[1] * std::imag(dx * phase)}};
}

struct Candidate {
    Point bins, grad;
    double loss, object_phase, probe_phase;
};
double dot(Point a, Point b) { return a[0] * b[0] + a[1] * b[1]; }

// BFGS in fractional FFT bins with a backtracking line search.
template <class Evaluate> Candidate refine(Candidate v, Evaluate evaluate) {
    double yy = 1, yx = 0, xx = 1;
    for (int iter = 0; iter < 60; ++iter) {
        if (std::hypot(v.grad[0], v.grad[1]) < 2e-13)
            break;
        Point step{-yy * v.grad[0] - yx * v.grad[1], -yx * v.grad[0] - xx * v.grad[1]};
        double length = std::hypot(step[0], step[1]);
        if (length > 1) {
            step[0] /= length;
            step[1] /= length;
        }
        bool accepted = false;
        for (int back = 0; back < 20; ++back) {
            auto trial = evaluate(Point{v.bins[0] + step[0], v.bins[1] + step[1]});
            double tolerance = 8 * std::numeric_limits<double>::epsilon() * (1 + std::abs(v.loss));
            if (trial.loss <= v.loss + 1e-4 * dot(step, v.grad) ||
                (trial.loss <= v.loss + tolerance &&
                 dot(trial.grad, trial.grad) < dot(v.grad, v.grad))) {
                Point dg{trial.grad[0] - v.grad[0], trial.grad[1] - v.grad[1]};
                double curvature = dot(step, dg);
                if (curvature > 0) {
                    Point hd{yy * dg[0] + yx * dg[1], yx * dg[0] + xx * dg[1]};
                    double factor = (1 + dot(dg, hd) / curvature) / curvature;
                    yy += factor * step[0] * step[0] - 2 * step[0] * hd[0] / curvature;
                    yx += factor * step[0] * step[1] -
                          (step[0] * hd[1] + hd[0] * step[1]) / curvature;
                    xx += factor * step[1] * step[1] - 2 * step[1] * hd[1] / curvature;
                }
                v = trial;
                accepted = true;
                break;
            }
            step[0] *= .5;
            step[1] *= .5;
        }
        if (!accepted)
            break;
    }
    return v;
}

struct ResidualNorms {
    double relative, symmetry_relative, absolute;
};

ResidualNorms residual(const Field &ref, const Field &other, double a, double phase, Point k,
                       const CrossField &field, std::span<const bool> mask) {
    double loss = 0;
    std::vector<Complex> xs(ref.width);
    for (int x = 0; x < ref.width; ++x)
        xs[x] = std::polar(1., k[1] * x);
    for (int y = 0; y < ref.height; ++y) {
        Complex row = std::polar(a, phase + k[0] * y);
        for (int x = 0; x < ref.width; ++x) {
            size_t i = size_t(y) * ref.width + x;
            if (mask.empty() || mask[i])
                loss += std::norm(row * xs[x] * other.values[i] - ref.values[i]);
        }
    }
    const double absolute = std::sqrt(loss);
    return {absolute / field.ref_norm, absolute / std::sqrt(field.norm_product) / std::sqrt(a), absolute};
}

ResidualNorms intensity_residual(const Field &ref, const Field &other, double scale,
                                 std::span<const bool> mask) {
    double loss = 0, target_energy = 0, aligned_energy = 0;
    const double intensity_scale = scale * scale;
    for (size_t i = 0; i < ref.values.size(); ++i) {
        if (!mask.empty() && !mask[i]) continue;
        const double target = std::norm(ref.values[i]);
        const double aligned = intensity_scale * std::norm(other.values[i]);
        const double delta = aligned - target;
        loss += delta * delta;
        target_energy += target * target;
        aligned_energy += aligned * aligned;
    }
    const double absolute = std::sqrt(loss);
    return {absolute / std::sqrt(target_energy), symmetric_relative_l2(loss, target_energy, aligned_energy), absolute};
}
} // namespace alignment_detail

// Minimize the mean symmetric squared field error, ||aligned-ref||^2/(||aligned|| ||ref||). The optional
// mask selects object pixels for both fitting and reporting; the probe is full.
// Transform O by scale*exp(i*(object_phase+k.r)), P by its reciprocal scale
// and exp(i*(probe_phase-k.u)). Nonzero ramps are approximate symmetries for
// fractional scan positions with bilinear interpolation.
ReconstructionComparison compare_reconstructions(const Field &O_ref, const Field &P_ref,
                                                 const Field &O, const Field &P,
                                                 std::span<const bool> object_mask = {}) {
    using namespace alignment_detail;
    CrossField object(O_ref, O, object_mask), probe(P_ref, P, {});
    const double scale = std::sqrt(probe.norm_ratio) / std::sqrt(object.norm_ratio);
    int h = std::max(object.h, probe.h), w = std::max(object.w, probe.w);
    Point bin{tau / h, tau / w};
    auto loss = spectrum(object, h, w, FFTW_BACKWARD);
    {
        auto mag = spectrum(probe, h, w, FFTW_FORWARD);
        for (size_t i = 0; i < loss.size(); ++i)
            loss[i] = -(loss[i] + mag[i]); // k-dependent part of the joint objective
    }
    // Keep four distinct local minima on the periodic frequency grid, plus zero.
    std::vector<std::pair<double, size_t>> seeds;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            size_t i = size_t(y) * w + x;
            if (seeds.size() == 4 && loss[i] >= seeds.back().first)
                continue;
            bool minimum = true;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx)
                    if (loss[size_t((y + h + dy) % h) * w + (x + w + dx) % w] < loss[i])
                        minimum = false;
            if (minimum) {
                seeds.emplace_back(loss[i], i);
                std::sort(seeds.begin(), seeds.end());
                if (seeds.size() > 4)
                    seeds.pop_back();
            }
        }
    auto evaluate = [&](Point q) {
        Point k{bin[0] * q[0], bin[1] * q[1]};
        auto o = correlation(object, k, bin);
        auto p = correlation(probe, {-k[0], -k[1]}, {-bin[0], -bin[1]});
        const double value = -(std::abs(o.value) + std::abs(p.value));
        Point grad{};
        for (int j = 0; j < 2; ++j)
            grad[j] = -(o.gradient[j] + p.gradient[j]);
        return Candidate{q, grad, value, -std::arg(o.value), -std::arg(p.value)};
    };
    auto best = refine(evaluate({0, 0}), evaluate);
    for (auto [value, i] : seeds) {
        if (i == 0)
            continue;
        double y = int(i / w), x = int(i % w);
        auto trial = refine(evaluate({y > h / 2 ? y - h : y, x > w / 2 ? x - w : x}), evaluate);
        if (trial.loss < best.loss)
            best = trial;
    }
    Point k{std::remainder(best.bins[0] * bin[0], tau), std::remainder(best.bins[1] * bin[1], tau)};
    const auto eo =
        residual(O_ref, O, scale, best.object_phase, k, object, object_mask);
    const auto ep = residual(P_ref, P, 1 / scale, best.probe_phase, {-k[0], -k[1]},
                             probe, {});
    const auto oi = intensity_residual(O_ref, O, scale, object_mask);
    const auto pi = intensity_residual(P_ref, P, 1 / scale, {});
    return {
        .object_error = eo.relative,
        .probe_error = ep.relative,
        .pair_error = std::hypot(eo.relative, ep.relative) / std::sqrt(2.),
        .scale = scale,
        .object_phase = best.object_phase,
        .probe_phase = best.probe_phase,
        .ramp_yx = k,
        .object_intensity_error = oi.relative,
        .illumination_intensity_error = pi.relative,
        .symmetry_object_error = eo.symmetry_relative,
        .symmetry_probe_error = ep.symmetry_relative,
        .symmetry_pair_error = std::hypot(eo.symmetry_relative, ep.symmetry_relative) / std::sqrt(2.),
        .symmetry_object_intensity_error = oi.symmetry_relative,
        .symmetry_illumination_intensity_error = pi.symmetry_relative,
        .absolute_object_error = eo.absolute,
        .absolute_probe_error = ep.absolute,
        .absolute_pair_error = std::hypot(eo.absolute, ep.absolute),
        .absolute_object_intensity_error = oi.absolute,
        .absolute_illumination_intensity_error = pi.absolute};
}
} // namespace ptycho
