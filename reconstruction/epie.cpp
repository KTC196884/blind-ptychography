#include "epie_internal.hpp"
#include <omp.h>

namespace epie {
bool exact_method() { return false; }

namespace {
using detail::BilinearPatch;
using detail::Peaks;
using detail::Workspace;

inline Complex product(Complex x, Complex y) {
    // Match the separate products in Apple Clang's complex<double> multiply.
    // Keeping these explicit also lets the compiler vectorize adjacent pixels.
#ifdef __clang__
#pragma clang fp contract(off)
#endif
    return {x.real() * y.real() - x.imag() * y.imag(), x.real() * y.imag() + x.imag() * y.real()};
}

// Split the cyclic shift at the wrap point. Both spans are contiguous even for
// odd sizes, off-centre beams, and a shift of zero.
template <class Visit> inline void spans(Complex *row, int width, int cut, Visit visit) {
    if (cut)
        visit(0, cut, row + (width - cut));
    visit(cut, width - cut, row);
}

// Select the nonzero interpolation axes once per patch. On an integer
// boundary the unused neighbouring row or column may be outside the object.
template <bool X, bool Y, bool Update>
Peaks form_exit_wave(Workspace &ws, const Field &obj, const Field &probe, const BilinearPatch &s,
                     int threads) {
    const int w = ws.w;
    const auto *origin = &obj(s.top, s.left);
    const double a = s.weights[0], b = s.weights[1], c = s.weights[2], d = s.weights[3];
    double p2 = 0, q2 = 0;
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1) reduction(max : p2, q2)
    for (int y = 0; y < ws.h; ++y) {
        const Complex *src = origin + size_t(y) * obj.width;
        const Complex *p = &probe(y, 0);
        Complex *q = &ws.patch(y, 0);
        Complex *row = ws.buffer.get() + ws.shifted[y * w + w / 2];
        spans(row, w, w / 2, [&](int start, int len, Complex *out) {
            for (int i = 0; i < len; ++i) {
                const int x = start + i;
                Complex v = a * src[x];
                if constexpr (X)
                    v += b * src[x + 1];
                if constexpr (Y)
                    v += c * src[obj.width + size_t(x)];
                if constexpr (X && Y)
                    v += d * src[obj.width + size_t(x) + 1];
                q[x] = v;
                out[i] = product(v, p[x]);
                if constexpr (Update) {
                    p2 = std::max(p2, std::norm(p[x]));
                    q2 = std::max(q2, std::norm(v));
                }
            }
        });
    }
    return {p2, q2};
}

template <bool Update>
Peaks prepare(Workspace &ws, const Field &obj, const Field &probe, const BilinearPatch &s,
              int threads) {
    const bool x = s.weights[1] != 0 || s.weights[3] != 0;
    const bool y = s.weights[2] != 0 || s.weights[3] != 0;
    if (y)
        return x ? form_exit_wave<true, true, Update>(ws, obj, probe, s, threads)
                 : form_exit_wave<false, true, Update>(ws, obj, probe, s, threads);
    return x ? form_exit_wave<true, false, Update>(ws, obj, probe, s, threads)
             : form_exit_wave<false, false, Update>(ws, obj, probe, s, threads);
}

template <bool Update>
double project_detector(Workspace &ws, const Frames &frames, size_t f, int threads,
                        double *residuals) {
    const int w = ws.w, cx = frames.beam_center_yx[1];
    const auto *target = frames.amplitudes.data() + f * ws.n;
    const auto *mask = frames.mask.data() + (frames.mask.size() == size_t(ws.n) ? 0 : f * ws.n);
    const double scale = ws.scale;
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1)
    for (int y = 0; y < ws.h; ++y) {
        Complex *row = ws.buffer.get() + ws.detector_indices[y * w + cx];
        spans(row, w, cx, [&](int start, int len, Complex *buf) {
            for (int i = 0; i < len; ++i) {
                const int k = y * w + start + i;
                if (!mask[k]) {
                    buf[i] = 0;
                    if constexpr (!Update)
                        residuals[k] = 0;
                    continue;
                }
                const Complex field = buf[i] * scale;
                const double mag = std::abs(field);
                const Complex phase = mag > 0 ? field / mag : Complex(1);
                if constexpr (Update) {
                    buf[i] = target[k] * phase - field;
                } else {
                    const double residual = mag - target[k];
                    residuals[k] = residual;
                    buf[i] = residual * phase;
                }
            }
        });
    }
    // Square during the serial sum to preserve the original rounding order.
    double sum = 0;
    if constexpr (!Update)
        for (int k = 0; k < ws.n; ++k)
            sum += residuals[k] * residuals[k];
    return sum;
}

// Horizontal gather. A pixel receives the previous correction first, just as
// in BilinearPatch::scatter. A zero right weight never touches the extra column.
inline void add_row(Complex *__restrict dst, const Complex *__restrict src, int w, double left,
                    double right) {
    if (right) {
        dst[0] += left * src[0];
        for (int x = 1; x < w; ++x) {
            dst[x] += right * src[x - 1];
            dst[x] += left * src[x];
        }
        dst[w] += right * src[w - 1];
    } else {
        for (int x = 0; x < w; ++x)
            dst[x] += left * src[x];
    }
}

template <bool Update>
void backproject(const Workspace &ws, const BilinearPatch &s, const Field &probe, Field &dest_o,
                 Field &dest_p, double eta_o, double eta_p, int threads, Complex *scratch) {
    const double a = s.weights[0], b = s.weights[1], c = s.weights[2], d = s.weights[3];
    const int w = ws.w, h = ws.h;
    const auto first = [=](int t) { return int(size_t(h) * t / threads); };
    // Adjacent stripes share at most one output row. Defer the top contribution
    // of each stripe so every write is exclusive and the vertical order is fixed.
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1)
    for (int t = 0; t < threads; ++t) {
        const int begin = first(t), end = first(t + 1);
        for (int y = begin; y < end; ++y) {
            const bool defer = t && y == begin && (c || d);
            Complex *corr = scratch + (size_t(2) * t + defer) * w;
            const Complex *p = &probe(y, 0), *q = &ws.patch(y, 0);
            Complex *dp = &dest_p(y, 0);
            auto *row = ws.buffer.get() + ws.shifted[y * w + w / 2];
            spans(row, w, w / 2, [&](int start, int len, const Complex *buf) {
                for (int i = 0; i < len; ++i) {
                    const int x = start + i;
                    const Complex g = buf[i] * ws.scale;
                    if constexpr (Update) {
                        corr[x] = product(eta_o * std::conj(p[x]), g);
                        dp[x] += product(eta_p * std::conj(q[x]), g);
                    } else {
                        corr[x] = product(std::conj(p[x]), g);
                        dp[x] += product(std::conj(q[x]), g);
                    }
                }
            });
            Complex *dst = &dest_o(s.top + y, s.left);
            if (!defer)
                add_row(dst, corr, w, a, b);
            if (c || d)
                add_row(dst + dest_o.width, corr, w, c, d);
        }
    }
    if (c || d)
        for (int t = 1; t < threads; ++t)
            add_row(&dest_o(s.top + first(t), s.left), scratch + (size_t(2) * t + 1) * w, w, a, b);
}
} // namespace

FftwWisdom reconstruct(Field &obj, Field &probe, const Frames &frames,
                       std::span<const std::vector<int>> orders, Parameters params,
                       std::vector<SweepHistory> &history, const FftwWisdom *saved) {
    Workspace ws(probe.height, probe.width, saved ? saved->threads : params.fft_threads,
                 frames.beam_center_yx, saved);
    // Limit tiny grids to useful work per stripe. FFTW uses its own plan.
    const int limit =
        std::getenv("OMP_NUM_THREADS") ? omp_get_max_threads() : std::min(4, omp_get_max_threads());
    const int threads = std::min({limit, ws.h, 1 + (ws.n - 1) / 16384});
    std::vector<Complex> scratch(size_t(2) * threads * ws.w);
    // With enough CPU threads, overlap two independent history frames. FFTW
    // planning stays serial. Each lane uses a private buffer with the exact
    // same wisdom, while the final gradient accumulation remains ordered.
    const int lanes = threads >= 4 && frames.positions.size() >= 2 ? 2 : 1;
    const int history_threads = lanes == 2 ? 1 : threads;
    std::unique_ptr<Workspace> other;
    if (lanes == 2)
        other = std::make_unique<Workspace>(ws.h, ws.w, ws.wisdom.threads, frames.beam_center_yx,
                                            &ws.wisdom);
    std::vector<double> residuals(size_t(lanes) * ws.n);
    Field go = detail::buffer_like(obj), gp = detail::buffer_like(probe);
    history.clear();
    history.reserve(orders.size());
    for (const auto &order : orders) {
        // Only pixels within a frame are independent. Use the original p[x]
        // and cached patch for both corrections before changing that pixel.
        for (int f : order) {
            const BilinearPatch s(frames.positions[f]);
            const auto [p2, q2] = prepare<true>(ws, obj, probe, s, threads);
            fftw_execute(ws.forward.get());
            project_detector<true>(ws, frames, f, threads, nullptr);
            fftw_execute(ws.inverse.get());
            backproject<true>(ws, s, probe, obj, probe, p2 > 0 ? params.beta / p2 : 0,
                              q2 > 0 ? params.alpha / q2 : 0, threads, scratch.data());
        }
        // Freeze the completed iterate and accumulate the full objective and
        // both gradients in measurement order regardless of the update order.
        std::fill(go.values.begin(), go.values.end(), Complex{});
        std::fill(gp.values.begin(), gp.values.end(), Complex{});
        double loss = 0;
#pragma omp parallel for ordered schedule(static, 1) num_threads(lanes) if (lanes > 1)
        for (size_t f = 0; f < frames.positions.size(); ++f) {
            const int lane = omp_get_thread_num();
            Workspace &part = lane == 0 ? ws : *other;
            const BilinearPatch s(frames.positions[f]);
            prepare<false>(part, obj, probe, s, history_threads);
            fftw_execute(part.forward.get());
            const double sum = project_detector<false>(part, frames, f, history_threads,
                                                       residuals.data() + size_t(lane) * ws.n);
            fftw_execute(part.inverse.get());
#pragma omp ordered
            {
                loss += sum;
                backproject<false>(part, s, probe, go, gp, 1, 1, history_threads, scratch.data());
            }
        }
        SweepHistory row{};
        row.sweep = history.size() + 1;
        row.loss = 0.5 * loss;
        row.probe_gradient_norm = std::sqrt(detail::norm_sq(gp));
        row.object_gradient_norm = std::sqrt(detail::norm_sq(go));
        row.probe_max_abs = detail::max_abs(probe);
        row.object_max_abs = detail::max_abs(obj);
        row.alpha.assign(order.size(), params.alpha);
        row.beta.assign(order.size(), params.beta);
        history.push_back(std::move(row));
        std::fprintf(stderr, "Completed sweep %zu/%zu, loss %.10g\n", history.size(), orders.size(),
                     history.back().loss);
    }
    return std::move(ws.wisdom);
}
} // namespace epie
