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

| Path relative to the results root | Contents |
|---|---|
| `runs.csv` | Run IDs, datasets, windows, initial fields, gains, order, series and available field checkpoints |
| `R0001/run.json` | Run configuration and code revision when known |
| `R0001/sweep_0100.h5` | Complex `obj` and `probe`, actual scan orders, gains, sweep count and FFTW wisdom when available |
| `R0001/history_sweep_0100.h5` | Optional per-sweep loss, gradient norms and available peak amplitudes |
| `R0001/metrics.json` | Final relative diffraction amplitude error keyed by checkpoint filename |
| `metrics.h5` | Scalar index with keys like `R0001/sweep_0100/relative_amplitude_error` and relative checkpoint paths |
| `legacy_paths.csv` | Original path to new path for each migrated field or history |

Choose a run by its row in `runs.csv`. The number is a stable identifier. A different `series` can identify an independent repeat with the same numerical settings. Older unnamed checkpoints whose sweep count was unavailable locally retain the filename `baseline.h5` or `history_baseline.h5`. Read `parameters/sweeps` from the file to get its count. The original baseline, named checkpoints and wisdom replay are recorded separately when their common trajectory was unverified.
