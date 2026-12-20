#include "epie_internal.hpp"
#include <omp.h>
#include <random>

namespace {
using namespace epie;

void check(bool ok, const char *message) {
    if (!ok) throw std::runtime_error(message);
}

void check_case(int h, int w, bool shared_mask) {
    // Integer boundaries, one-axis interpolation and fully fractional patches.
    const std::vector<Position> positions{{2, 3}, {0.25, 3}, {2, 1.25}, {1.75, 0.35}, {0, 0}};
    const std::vector<std::vector<int>> orders{{4, 0, 2, 1, 3}, {3, 1, 2, 0, 4}};
    const Parameters params{0.3, 0.65, 1};
    std::mt19937 rng(123);
    std::uniform_real_distribution<double> sample(0.1, 1.0);
    auto field = [&](int rows, int cols) {
        Field result{rows, cols, std::vector<Complex>(rows * cols)};
        for (auto &v : result.values) v = {sample(rng), sample(rng)};
        return result;
    };
    auto obj = field(h + 2, w + 3), probe = field(h, w);
    if (shared_mask) std::fill(obj.values.begin(), obj.values.end(), Complex{});
    const size_t n = size_t(h) * w;
    std::vector<double> amplitudes(n * positions.size());
    const size_t count = shared_mask ? n : amplitudes.size();
    auto mask = std::make_unique<bool[]>(count);
    for (size_t i = 0; i < count; ++i) mask[i] = (i % 7 != 0);
    for (size_t i = 0; i < amplitudes.size(); ++i)
        amplitudes[i] = mask[i % count] ? sample(rng) : std::numeric_limits<double>::quiet_NaN();
    const Frames frames{positions, amplitudes, {mask.get(), count}, {h - 1, w / 3}};

    omp_set_num_threads(1);
    auto o = obj, p = probe;
    std::vector<SweepHistory> expected;
    auto wisdom = reconstruct(o, p, frames, orders, params, expected, nullptr);
    check(expected.size() == orders.size(), "incomplete history");
    // Independently check the final history with the shared scalar evaluator.
    detail::Workspace ws(h, w, 1, frames.beam_center_yx, &wisdom);
    detail::HistoryWorkspace gradients{detail::buffer_like(o), detail::buffer_like(p)};
    auto scalar = detail::evaluate_history(orders.size(), ws, gradients, o, p, frames);
    auto close = [](double x, double y) {
        return std::isfinite(x) && std::isfinite(y) && std::abs(x-y) <= 1e-12 * std::max(1., std::abs(y));
    };
    check(close(scalar.loss, expected.back().loss) &&
          close(scalar.object_gradient_norm, expected.back().object_gradient_norm) &&
          close(scalar.probe_gradient_norm, expected.back().probe_gradient_norm), "scalar history differs");

    for (int threads : {2, 4}) {
        omp_set_num_threads(threads);
        auto x = obj, y = probe;
        std::vector<SweepHistory> actual;
        reconstruct(x, y, frames, orders, params, actual, &wisdom);
        check(x.values == o.values && y.values == p.values, "thread-dependent reconstruction");
        check(actual.size() == orders.size(), "missing sweep");
        for (size_t i = 0; i < orders.size(); ++i) {
            const auto &a = actual[i], &b = expected[i];
            check(a.sweep == i + 1 && a.loss == b.loss &&
                  a.probe_gradient_norm == b.probe_gradient_norm &&
                  a.object_gradient_norm == b.object_gradient_norm &&
                  a.probe_max_abs == b.probe_max_abs && a.object_max_abs == b.object_max_abs,
                  "thread-dependent history");
            check(a.alpha == std::vector<double>(positions.size(), params.alpha) &&
                  a.beta == std::vector<double>(positions.size(), params.beta), "incorrect gains");
        }
    }
}
} // namespace

int main() {
    omp_set_dynamic(0);
    // Both rectangular grids are large enough to use four stripes and two history lanes.
    check_case(255, 257, false);
    check_case(256, 224, true);
}
