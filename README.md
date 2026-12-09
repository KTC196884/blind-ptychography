# Blind ptychography

C++20 ePIE reconstruction for measured scans 9394 and 9880 and the simulated Cameraman dataset. Each reconstruction uses the selected detector window as its full computational grid.

## Build and run

Install a C++20 compiler, CMake, FFTW with threads and HDF5 with C++ support. On macOS with Homebrew:

```sh
brew install cmake fftw hdf5
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

The Git checkout contains code, manifests, notebooks and small reference scan-order tables. Supply the prepared input files `measurements.h5`, `objects.h5` and `probes.h5` under `datasets/<dataset>/<window>/` before computing new fields. The measured-data preparation and Cameraman simulation share the initializers described in the [dataset guide](datasets/README.md).

Open [acquisition_768.ipynb](experiments/acquisition_768.ipynb) with the project Python environment. It compares three initial objects and two initial probes with acquisition order and equal gains of 0.5. Two separate processes can run at once, each using two FFTW threads for new plans. A continuation restores the parent checkpoint's plan and thread count. The native options are listed by `build/run_epie --help`.

## Results

Set `PTYCHO_RESULTS_ROOT` to select an external results directory. On macOS the default is `iCloud Drive/ptychography-results/`. Use one machine as the writer for a given results root. Multiple local workers can write distinct runs.

Browse results as `<dataset>_<window>/<object>/<probe>/a<alpha>_b<beta>_<order>/<series>/`. For example, `9880_768/O02/Gaussian/a0.5_b0.5_acquisition/acquisition_768/sweep_0200.h5` is the sweep-200 checkpoint for the independent random phase and Gaussian initial probe. The series keeps independent experiments with identical settings separate.

| Initial object | Input key (without `O0_`) |
|---|---|
| O01 | `ones` |
| O02 | `ones_phase_uniform_pi_seed0` |
| O03 | `ones_phase_rms0p3_sigma8_seed0` |
| O04, O05, O06 | `uniform_seed0`, `uniform_seed1`, `uniform_seed2` |
| O07, O08, O09 | `uniform_0p5_1_seed0`, `uniform_0p5_1_seed1`, `uniform_0p5_1_seed2` |

Probe directories `P0` and `Gaussian` correspond to the input keys `P0` and `P0_D80_d36_z600_w50`. See the [dataset guide](datasets/README.md) for their optical settings and object initialization formulas.

Each run directory contains `run.json`, field checkpoints (`sweep_0100.h5`, etc.), optional companion histories (`history_sweep_0100.h5`) and any final amplitude errors in `metrics.json`. Older unnamed checkpoints retain `baseline.h5` where the sweep count was unavailable locally. Read `parameters/sweeps` for its count.

At the results root, `runs.csv` maps stable IDs to run paths and configurations. The scalar index `metrics.h5` keeps keys such as `R0001/sweep_0100/relative_amplitude_error` and stores the current relative checkpoint path in the `checkpoint` attribute. For migrated files, `legacy_paths.csv` maps the original experiment path and former numbered path to the current path.
