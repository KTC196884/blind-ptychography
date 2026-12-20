# Ptychography project instructions

Keep the 768 experiment matrix, checkpoint schedule and worker defaults in `reconstruction/acquisition_768.cpp`. Keep Python dataset preparation, demo notebooks, tests and their environment available. Display exploratory figures inline. Use the saved fields and exact run configuration for comparisons. The [dataset guide](datasets/README.md) describes initial objects and probes.

Keep formal fields in the external results root described in the [README](README.md). Use unpadded identifiers and checkpoint names, for example `cameraman_768/O2/P1/stepsize0/scan0/fixed_768/sweep100.h5`. The codebook is `parameters.json`. Keep datasets and research materials local. Allocate IDs through the C++ catalog in `reconstruction/catalog.cpp`. Write fields and per-sweep histories through the native runner. Each worker owns a single run at a time. The fixed 768 batch defaults to two workers, each with two OpenMP threads and two FFTW threads per new plan. Rebuild derived indexes with `collect` after the workers finish.

Fixed ePIE lives in `reconstruction/epie.cpp`. Keep its FP64 OpenMP pixel loops, serial frame updates, and ordered history accumulation. A single run defaults to at most four OpenMP threads. Keep the exact solver independent of OpenMP. Use CTest to check both solvers. Compare numerical results with the same inputs and FFTW wisdom.

Retain one canonical field checkpoint per run and sweep. Check the previous scan orders form a strict prefix before continuation. Preserve the stored FFTW plan and threads when available, and record any use of a fresh plan for legacy checkpoints. Keep numerical outputs, private inputs and temporary builds outside Git.

Keep original slides and research analyses local. Support full and 768 inputs. Both solvers must record every sweep and both gains for each frame. Keep fixed ePIE and exact amplitude search in separate translation units. Preserve the original input fields. O1 is ones, O2–O4 are uniform amplitude seeds 0–2. The 768 batch is fixed ePIE only. Exclude O1 from single-run exact search. Use alpha for the probe and beta for the object in this comparison.
