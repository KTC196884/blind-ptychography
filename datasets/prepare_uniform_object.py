"""Prepare uniform object inputs on the same physical grids as the ones inputs."""
import argparse
from pathlib import Path

import h5py
import numpy as np

if __package__:
    from .object_initializations import store_initial
else:
    from object_initializations import store_initial


def prepare(dataset, seed):
    folder = Path(__file__).resolve().parent / dataset
    full = folder / "full" / "objects.h5"
    key = "O0_ones"
    with h5py.File(full) as data:
        template = data[key][()]
        obj = np.random.default_rng(seed).uniform(size=template.shape).astype(template.dtype)
    geometry = full.with_name("measurements.h5")
    with h5py.File(geometry) as data:
        pitch = data["object_pixel_yx_m"][()]

    for size in ("full", "448", "768"):
        source = folder / size / "objects.h5"
        initial = obj
        if size != "full":
            with h5py.File(source) as data:
                shape = data[key].shape
            geometry = source.with_name("measurements.h5")
            with h5py.File(geometry) as data:
                ratio_yx = data["object_pixel_yx_m"][()] / pitch
            indices = []
            for n, native, ratio in zip(shape, obj.shape, ratio_yx):
                axis = np.arange(n)
                indices.append(np.clip(np.rint(4 + (axis - 4) * ratio).astype(int),
                                       axis, native - n + axis))
            initial = obj[np.ix_(*indices)]
        info = dict(object_initialization="uniform_real", object_seed=seed)
        if size != "full":
            info.update(source_file="../full/objects.h5", source_key=f"O0_uniform_seed{seed}")
        store_initial(source, f"uniform_seed{seed}", initial, info)
        print(source, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan", choices=("9880", "9394", "cameraman"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    prepare(args.scan, args.seed)
