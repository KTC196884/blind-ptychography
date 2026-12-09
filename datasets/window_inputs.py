"""Load one detector window and its selected initial object without copying the frame stack."""
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path

import h5py
import numpy as np


class _WindowArrays(Mapping):
    def __init__(self, measurements, objects, probes, object_key, probe_key):
        self.sources = {key: (measurements, key) for key in measurements.keys()}
        if object_key not in objects:
            raise KeyError(f"Unknown initial object {object_key}")
        if probe_key not in probes:
            raise KeyError(f"Unknown initial probe {probe_key}")
        self.sources.update(O0=(objects, object_key), P0=(probes, probe_key))

    def __getitem__(self, key):
        archive, member = self.sources[key]
        return archive[member][()]

    def __iter__(self):
        return iter(self.sources)

    def __len__(self):
        return len(self.sources)

    def __contains__(self, key):
        return key in self.sources


@contextmanager
def load_window(path, initialization=None, *, object_key=None, probe_key="P0"):
    """Open a measured window with independently selected object and probe, or a simulation input."""
    if initialization is not None and object_key is not None:
        raise TypeError("Specify either object_key or the legacy initialization argument")
    if object_key is None:
        object_key = "O0_ones" if initialization is None else "O0_" + initialization
    path = Path(path)
    if path.name == "measurements.h5":
        with (h5py.File(path, "r") as measurements,
              h5py.File(path.with_name("objects.h5"), "r") as objects,
              h5py.File(path.with_name("probes.h5"), "r") as probes):
            yield _WindowArrays(measurements, objects, probes, object_key, probe_key)
    else:
        if initialization is None and object_key != "O0_ones":
            raise KeyError(f"Combined input has no selectable object {object_key}")
        if probe_key != "P0":
            raise KeyError(f"Combined input has no selectable probe {probe_key}")
        with np.load(path, allow_pickle=False) as data:
            yield data
