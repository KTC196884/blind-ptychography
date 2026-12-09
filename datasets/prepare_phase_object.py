"""Prepare a unit-amplitude object on each native 768 grid for the phase comparison."""
from pathlib import Path
import json

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter

if __package__:
    from .object_initializations import store_initial
else:
    from object_initializations import store_initial


SMOOTH = "ones_phase_rms0p3_sigma8_seed0"
RANDOM = "ones_phase_uniform_pi_seed0"
DATASETS = ("cameraman", "9394", "9880")


def initial_object(shape, name):
    rng = np.random.Generator(np.random.PCG64(0))
    if name == RANDOM:
        return np.exp(1j * rng.uniform(-np.pi, np.pi, size=shape))
    if name != SMOOTH:
        raise ValueError(name)
    white = rng.standard_normal(shape)
    phase = gaussian_filter(white, sigma=8, mode="reflect", truncate=4)
    top, left = (np.array(shape) - 256) // 2
    region = phase[top:top + 256, left:left + 256]
    y, x = np.indices(region.shape, dtype=float) - 127.5
    design = np.column_stack([np.ones(region.size), y.ravel(), x.ravel()])
    offset, ky, kx = np.linalg.lstsq(design, region.ravel(), rcond=None)[0]
    phase -= (offset + ky * (np.arange(shape[0])[:, None] - top - 127.5)
              + kx * (np.arange(shape[1]) - left - 127.5))
    phase *= 0.3 / np.sqrt(np.mean(region**2))
    return np.exp(1j * phase)


def prepare(scan, name):
    folder = Path(__file__).resolve().parent / scan / "768"
    file = folder / "objects.h5"
    key = "O0_" + name
    info = dict(object_initialization="unit_amplitude_smooth_random_phase",
                object_seed=0, generator="NumPy PCG64 standard_normal",
                gaussian_sigma_px=8, gaussian_mode="reflect", gaussian_truncate=4,
                phase_rms_rad=0.3, calibration_roi="central 256 x 256 pixels",
                detrend="subtract affine least-squares phase fitted on calibration ROI",
                derivation="generated directly on this 768-window object grid")
    if name == RANDOM:
        info = dict(object_initialization="unit_amplitude_iid_random_phase",
                    object_seed=0, generator="NumPy PCG64 uniform",
                    phase_interval_rad="[-pi, pi)",
                    derivation="generated directly on this 768-window object grid")
    with h5py.File(file) as h:
        obj = initial_object(h["O0_ones"].shape, name)
        if key in h:
            if not np.allclose(obj, h[key][:], rtol=0, atol=1e-12):
                raise ValueError(f"Existing initialization differs: {file}:{key}")
            metadata = json.loads((folder / "metadata.json").read_text())
            if (metadata["object_initializations"].get(name) == dict(info, detector_window="768")
                    and key in metadata["object_keys"]):
                return
    store_initial(file, name, obj, info)


if __name__ == "__main__":
    for name in (RANDOM, SMOOTH):
        for scan in DATASETS:
            prepare(scan, name)
            print(f"{scan}/768: {name}", flush=True)
