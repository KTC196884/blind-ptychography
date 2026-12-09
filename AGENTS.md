# Ptychography project instructions

Keep the 768 experiment matrix, checkpoint schedule and worker defaults in `experiments/acquisition_768.cpp`. Keep Python dataset preparation, demo notebooks, tests and their environment available. Display exploratory figures inline. Use the saved fields and exact run configuration for comparisons. The [dataset guide](datasets/README.md) describes initial objects and probes.

Keep formal fields in the external results root described in the [README](README.md). Use unpadded identifiers and checkpoint names, for example `9880_768/O2/P1/stepsize0/scan0/acquisition_768/sweep200.h5`. The codebook is `parameters.json`. Keep datasets and research materials local. Allocate IDs through the C++ catalog in `reconstruction/catalog.cpp`. Write fields and optional histories through the native runner. Each worker owns a single run at a time. The 768 C++ batch defaults to two workers and two FFTW threads per new native plan. Rebuild derived indexes with `collect` after the workers finish.

Retain one canonical field checkpoint per run and sweep. Check the previous scan orders form a strict prefix before continuation. Preserve the stored FFTW plan and threads when available, and record any use of a fresh plan for legacy checkpoints. Keep numerical outputs, private inputs and temporary builds outside Git.

---
