"""Run one acquisition-order trajectory in a numbered results directory."""
import json
import math
from pathlib import Path
import subprocess
import tempfile

import h5py
import numpy as np

from .catalog import lock, write_json


def run_acquisition(root, folder, checkpoints, fft_threads=2):
    with lock(folder):
        config = json.loads((folder / "run.json").read_text())["configuration"]
        if config["alpha"] != config["beta"] or config["order"] != "acquisition":
            raise ValueError("This batch uses equal gains and acquisition order")
        metrics_file = folder / "metrics.json"
        errors = json.loads(metrics_file.read_text()) if metrics_file.exists() else {}
        manifest = root / "datasets" / config["dataset"] / config["window"] / "metadata.json"
        frames = json.loads(manifest.read_text())["intensity_shape"][0]
        for sweep in sorted(set(checkpoints)):
            if sweep < 1:
                raise ValueError("Sweep counts must be positive")
            name = f"sweep_{sweep:04d}.h5"
            if name in errors:
                if not (folder / name).is_file():
                    raise FileNotFoundError(folder / name)
                continue
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "orders.h5"
                with h5py.File(path, "w") as schedule:
                    schedule["acquisition"] = np.tile(np.arange(frames, dtype=np.int32), (sweep, 1))
                command = [root / "build/run_epie", "--root", root, "--output", folder,
                           "--orders", path, "--scan", config["dataset"], "--window", config["window"],
                           "--object", config["object"], "--probe", config["probe"], "--step",
                           str(float(config["alpha"])), "--order", "acquisition", "--report-error",
                           "--fft-threads", str(fft_threads)]
                parents = [(int(p.stem[6:]), p) for p in folder.glob("sweep_*.h5")]
                parents = [p for n, p in sorted(parents) if n < sweep]
                if parents and not (folder / name).exists():
                    parent = parents[-1]
                    command.extend(["--resume-from", parent])
                    with h5py.File(parent, "r") as source:
                        if "fftw" not in source:
                            command.append("--allow-new-plan")
                            write_json(folder / f"{Path(name).stem}_plan.json",
                                       {"parent": parent.name, "new_plan": True, "threads": fft_threads})
                result = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True)
                error, = [float(line.split()[1]) for line in result.stdout.splitlines()
                          if line.startswith("relative_amplitude_error ")]
                if not math.isfinite(error) or error < 0:
                    raise ValueError(f"Invalid amplitude error for {folder / name}")
                errors[name] = error
                write_json(metrics_file, errors)
        return errors
