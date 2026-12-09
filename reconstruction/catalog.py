"""Numbered reconstruction runs. All paths stored in the catalog are relative."""
import csv
import fcntl
import json
import os
from contextlib import contextmanager
from pathlib import Path
import tempfile

import h5py


def results_root():
    override = os.environ.get("PTYCHO_RESULTS_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    cloud = Path.home() / "Library/Mobile Documents/com~apple~CloudDocs"
    if not cloud.is_dir():
        raise ValueError("Set PTYCHO_RESULTS_ROOT to the external results directory")
    return cloud / "ptychography-results"


@contextmanager
def lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".writer.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


@contextmanager
def staged(path):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, data):
    with staged(path) as tmp:
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def runs(root):
    return sorted(p for p in root.glob("R[0-9]*") if p.is_dir() and p.name[1:].isdigit())


def input_manifest(config, project):
    dataset = config["dataset"]
    window = config["window"]
    probe_dataset = "9880" if dataset == "cameraman" and config["probe"] != "P0" else dataset
    folder = Path("datasets") / dataset / window
    probe_folder = Path("datasets") / probe_dataset / window
    meta = json.loads((project / folder / "metadata.json").read_text())
    probe_meta = json.loads((project / probe_folder / "metadata.json").read_text())
    return {
        "measurements": {"file": str(folder / "measurements.h5"), "sha256": meta.get("measurements_sha256")},
        "object": {"file": str(folder / "objects.h5"), "key": "O0_" + config["object"],
                   "sha256": meta.get("objects_sha256"),
                   "initialization": meta.get("object_initializations", {}).get(config["object"])},
        "probe": {"file": str(probe_folder / "probes.h5"), "key": config["probe"],
                  "sha256": probe_meta.get("probes_sha256")},
    }


def allocate(root, configs, revision=None, project=None):
    """Serialize ID allocation. An explicit series distinguishes independent replicates."""
    project = project or Path(__file__).resolve().parents[1]
    with lock(root):
        folders = runs(root)
        known = {}
        for folder in folders:
            descriptor = json.loads((folder / "run.json").read_text())
            signature = json.dumps(descriptor["configuration"], sort_keys=True)
            if signature in known:
                raise ValueError(f"Duplicate configuration in {folder} and {known[signature]}")
            known[signature] = folder
        number = max((int(p.name[1:]) for p in folders), default=0)
        selected = []
        for config in configs:
            key = json.dumps(config, sort_keys=True)
            if key not in known:
                number += 1
                folder = root / f"R{number:04d}"
                with tempfile.TemporaryDirectory(dir=root) as work:
                    candidate = Path(work) / folder.name
                    candidate.mkdir()
                    write_json(candidate / "run.json", dict(run_id=folder.name, configuration=config,
                                                           git_revision=revision, method="ePIE",
                                                           inputs=input_manifest(config, project)))
                    candidate.rename(folder)
                known[key] = folder
            selected.append(known[key])
        return selected


def collect(root):
    """Publish derived indexes after workers have atomically saved their own metrics."""
    with lock(root), staged(root / "runs.csv") as table, staged(root / "metrics.h5") as index:
        with table.open("w", newline="") as stream, h5py.File(index, "w") as metrics:
            writer = csv.writer(stream)
            writer.writerow(["run_id", "series", "dataset", "window", "object", "probe", "alpha", "beta",
                             "order", "field_checkpoints"])
            for folder in runs(root):
                config = json.loads((folder / "run.json").read_text())["configuration"]
                fields = sorted(p.name for p in folder.glob("*.h5") if not p.name.startswith("history_"))
                writer.writerow([folder.name, *(config[k] for k in
                    ("series", "dataset", "window", "object", "probe", "alpha", "beta", "order")), " ".join(fields)])
                file = folder / "metrics.json"
                for name, error in (json.loads(file.read_text()) if file.exists() else {}).items():
                    if name not in fields:
                        raise ValueError(f"Metric references missing field {folder / name}")
                    key = f"{folder.name}/{Path(name).stem}/relative_amplitude_error"
                    metrics[key] = error
                    metrics[key].attrs["checkpoint"] = f"{folder.name}/{name}"
