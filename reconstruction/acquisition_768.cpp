#include "experiment.hpp"

namespace experiment {
Batch comparison_768() {
    Batch batch{.configs={}, .checkpoints={10,40,100}, .workers=2, .fft_threads=2, .omp_threads=2};
    constexpr double gain = 0.5;
    for (auto object : {"uniform_seed0","uniform_seed1","uniform_seed2"})
        for (auto probe : {"P0","P0_D80_d36_z600_w50"}) {
            if (std::string_view(object)=="uniform_seed2" && std::string_view(probe)!="P0") continue;
            batch.configs.push_back({"cameraman","768",object,probe,gain,gain,"acquisition",
                                     "fixed_768"});
        }
    return batch;
}
} // namespace experiment
