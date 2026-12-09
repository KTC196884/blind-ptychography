#include "experiment.hpp"

namespace experiment {
Batch acquisition_768() {
    Batch batch{.configs = {}, .checkpoints = {100, 200}, .workers = 2, .fft_threads = 2};
    for (auto object : {"ones_phase_uniform_pi_seed0", "ones_phase_rms0p3_sigma8_seed0", "ones"})
        for (auto dataset : {"cameraman", "9394", "9880"})
            for (auto probe : {"P0", "P0_D80_d36_z600_w50"})
                batch.configs.push_back({dataset, "768", object, probe, 0.5, 0.5,
                                         "acquisition", "acquisition_768"});
    return batch;
}
}
