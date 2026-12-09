# Ptychography project instructions

Keep experiment configuration and comparisons in the corresponding notebook. Display exploratory figures inline. Use the saved fields and exact run configuration for comparisons. The [dataset guide](datasets/README.md) describes initial objects and probes.

Keep formal fields in the external results root described in the [README](README.md). Allocate IDs centrally with `reconstruction.catalog.allocate`. Write fields and optional histories through the native runner. Each worker owns a single run at a time. Rebuild derived indexes with `collect` after the workers finish.

Retain one canonical field checkpoint per run and sweep. Check the previous scan orders form a strict prefix before continuation. Preserve the stored FFTW plan and threads when available, and record any use of a fresh plan for legacy checkpoints. Keep numerical outputs, private inputs and temporary builds outside Git.
