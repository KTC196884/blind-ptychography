# Blind ptychography

C++20 ePIE reconstruction for measured scans 9394 and 9880 and the simulated Cameraman dataset. Each reconstruction uses the selected detector window as its full computational grid.

---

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

CMake builds one executable, `build/run_epie`, directly from the reconstruction, HDF5 I/O and metrics sources. The entire `build/` directory is generated and can be rebuilt with the commands above.

The Git checkout contains code, manifests, notebooks and small reference scan-order tables. Keep private inputs, papers, questions and slides on the local machine. Supply the prepared input files `measurements.h5`, `objects.h5` and `probes.h5` under `datasets/<dataset>/<window>/` before computing new fields. The measured-data preparation and Cameraman simulation share the initializers described in the [dataset guide](datasets/README.md).

Open [acquisition_768.ipynb](experiments/acquisition_768.ipynb) with the project Python environment. It compares three initial objects and two initial probes with acquisition order and equal gains of 0.5. The notebook defaults to at most two concurrent native processes, each using two FFTW threads for new plans. Calling the binary directly starts one process and defaults to two FFTW threads. A continuation restores the parent checkpoint's plan and thread count. The native options are listed by `build/run_epie --help`.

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

Field checkpoints contain complex `obj` and `probe`, gains and the actual scan order table. Optional files such as `history_sweep100.h5` hold per-sweep solver diagnostics. Final diffraction amplitude errors live in `metrics.json`. The derived index `metrics.h5` stores scalar keys such as `R1/sweep100/relative_amplitude_error` and relative checkpoint paths. Use `runs.csv` to find a run and `legacy_paths.csv` to translate earlier paths.

---
