# Blind ptychography

C++20 ePIE reconstruction for measured scans 9394 and 9880 and the simulated Cameraman dataset. Each reconstruction uses the selected detector window as its full computational grid.

---

## Build and run

Build from the repository root on macOS or Linux with a C++20 compiler, CMake, HDF5 C++, threaded FFTW and nlohmann/json. On macOS with Homebrew:

```sh
brew install cmake fftw hdf5 nlohmann-json
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/run_epie acquisition-768 --plan
```

The plan prints the parameter combinations and checkpoint schedule without opening inputs or writing results. Edit [acquisition_768.cpp](experiments/acquisition_768.cpp) and rebuild to change the experiment. The default grid compares three datasets, three initial objects and two initial probes with acquisition order and equal gains of 0.5. Two native worker processes can run concurrently, each using two FFTW threads for new plans.

With prepared HDF5 inputs under `datasets/<dataset>/<window>/`, run:

```sh
./build/run_epie acquisition-768
```

The batch saves sweep 100, resumes to sweep 200, updates the catalog and prints the final relative amplitude errors. Repeating the command reuses completed checkpoints and metrics. Use `--root PROJECT` to select the input checkout and `--results DIR` to select an output root. A distinct series in the C++ configuration identifies an independent repeat. Acquisition order is generated in memory. For a named order, set the batch's `orders_file` to an HDF5 schedule covering every requested sweep.

[run_epie.cpp](reconstruction/run_epie.cpp) dispatches single and batch runs. Both use [checkpoint.cpp](reconstruction/checkpoint.cpp) for loading, continuation and saving. The C++ interface in [epie.hpp](reconstruction/epie.hpp) updates the object and probe in place. Follow `reconstruct → epie_sweep → update_frame` in [epie.cpp](reconstruction/epie.cpp) for the numerical steps. With history enabled, `evaluate_history` computes loss and gradients at the end of each sweep.

The low-level single-run CLI supports explicit order files, history, FFTW replay and continuation. Run `./build/run_epie --help` for its arguments. A continuation restores the plan and threads saved in the parent. [ptychography_metrics.cpp](reconstruction/ptychography_metrics.cpp) implements diffraction errors and field comparisons separately from the solver.

---

## Python dataset tools

Python is used for dataset preparation, demonstrations and their tests. The [dataset guide](datasets/README.md) describes the inputs and initial field generators. Prepare missing phase objects before launching a new 768 experiment. From the repository root, with the dataset environment activated:

```sh
python -m pip install -r requirements.txt
python -m datasets.prepare_phase_object
python -m unittest discover -s tests
```

An existing dataset virtual environment can be reused. For a fresh environment run `python3 -m venv .venv` and `source .venv/bin/activate` first. Keep private HDF5 inputs, papers, questions and slides local. The Git checkout includes the source, manifests, dataset notebooks and reference scan-order tables.

---

## Results

Set `PTYCHO_RESULTS_ROOT` to select an external results directory. On macOS the default is `iCloud Drive/ptychography-results/`. Use one machine as the writer for a given results root. Multiple local workers can write distinct runs.

The path is `<dataset>_<window>/<object>/<probe>/<step size>/<scan order>/<series>/sweep<N>.h5`. For example, `9880_768/O2/P1/stepsize0/scan0/acquisition_768/sweep200.h5` contains the sweep-200 object and probe for the independent random phase with Gaussian illumination. Series distinguish separate experiments with the same parameters.

| Directory | Meaning |
|---|---|
| O1 | Flat ones |
| O2, O3 | Independent uniform phase, smoothed phase (seed 0) |
| O4, O5, O6 | Uniform amplitude on [0, 1), seeds 0, 1, 2 |
| O7, O8, O9 | Uniform amplitude on [0.5, 1), seeds 0, 1, 2 |
| P0, P1 | Probe input keys `P0` and `P0_D80_d36_z600_w50` |
| stepsize0, stepsize1 | Ordered pairs (alpha, beta) of (0.5, 0.5) and (1.0, 1.0) |
| scan0 | Acquisition order |
| scan1, scan2, scan3 | Saved scan orders `random0`, `random1` and `random2` |

The dataset guide describes the [initial field formulas](datasets/README.md). The results root stores the full mapping in `parameters.json`. The catalog assigns new settings the next available code. Each run's `run.json` records the input keys, numerical parameters and run ID.

Field checkpoints contain complex `obj` and `probe`, gains and the actual scan order table. Optional files such as `history_sweep100.h5` hold per-sweep solver diagnostics. Final diffraction amplitude errors live in `metrics.json`. The derived index `metrics.h5` stores scalar keys such as `R1/sweep100/relative_amplitude_error` and relative checkpoint paths. Use `runs.csv` to find a run by its configuration and current checkpoint directory.

---
