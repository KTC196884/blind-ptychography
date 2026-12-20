#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace ptycho {
using Complex = std::complex<double>;
using std::size_t;

// Row-major complex image with its own buffer.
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
    // alpha scales the probe direction, beta the object direction.
    // Columns follow scan_orders[sweep], including for non-acquisition permutations.
    std::vector<double> alpha, beta;
    std::vector<double> relative_gap, evaluations, displacement_sq; // amplitude search only
    // Per frame in scan order, one or more outer rectangles with coordinate maps.
    std::vector<std::vector<std::array<double,10>>> regions;
};

// Non-owning views of the measured frames in acquisition order.
struct Frames {
    std::span<const Position> positions;
    std::span<const double> amplitudes;
    std::span<const bool> mask;
    std::array<int, 2> beam_center_yx;
};

struct Parameters {
    double alpha, beta;
    int fft_threads;
};

// Each executable links exactly one update kernel.
bool exact_method();

// Caller preconditions (unchecked):
// fft_threads, H and W must be positive, and H * W must fit in an int.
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
// Fixed gains are in (0,2). Exact search ignores both fixed gains (stored internally as 0).
// History is replaced with one entry per completed sweep, evaluated at its final O and P.
// Update both fields in place. A saved FFTW plan takes precedence over fft_threads.
// Return the wisdom needed to resume this trajectory from a checkpoint.
FftwWisdom reconstruct(Field &obj, Field &probe, const Frames &frames,
                       std::span<const std::vector<int>> scan_orders, Parameters params,
                       std::vector<SweepHistory> &history, const FftwWisdom *saved = nullptr);
} // namespace epie
