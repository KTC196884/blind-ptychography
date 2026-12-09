"""Parameter-based reconstruction directories with stable run IDs. All paths stored in the catalog are relative."""
import csv
import fcntl
import json
import os
import re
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


def default_codes():
    return {
        "object": {f"O{i}": name for i, name in enumerate((
            "ones", "ones_phase_uniform_pi_seed0", "ones_phase_rms0p3_sigma8_seed0",
            *(f"uniform_seed{i}" for i in range(3)),
            *(f"uniform_0p5_1_seed{i}" for i in range(3))), start=1)},
        "probe": {"P0": "P0", "P1": "P0_D80_d36_z600_w50"},
        "stepsize": {"stepsize0": [0.5, 0.5], "stepsize1": [1.0, 1.0]},
        "scan": {"scan0": "acquisition", **{f"scan{i+1}": f"random{i}" for i in range(3)}},
    }


def load_codes(root):
    file = root / "parameters.json"
    return json.loads(file.read_text()) if file.exists() else default_codes()


def run_path(config, codes=None, *, register=False):
    """New parameter values receive permanent IDs under the results-root lock."""
    if codes is None:
        codes = default_codes()
    for field in ("dataset", "window", "object", "probe", "order", "series"):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", config[field]):
            raise ValueError(f"Invalid {field}: {config[field]!r}")
    path = Path(f"{config['dataset']}_{config['window']}")
    for kind, prefix, value in (("object", "O", config["object"]), ("probe", "P", config["probe"]),
                                ("stepsize", "stepsize", [config["alpha"], config["beta"]]),
                                ("scan", "scan", config["order"])):
        table = codes[kind]
        matches = [code for code, stored in table.items() if stored == value]
        if not matches and register:
            number = max(int(code[len(prefix):]) for code in table) + 1
            matches = [f"{prefix}{number}"]
            table[matches[0]] = value
        if len(matches) != 1:
            raise ValueError(f"Expected one {kind} code for {value!r}")
        path /= matches[0]
    return path / config["series"]


def entries(root):
    if next(root.glob("R[0-9]*/run.json"), None) or next(root.glob("*/*/*/*/*/run.json"), None):
        raise ValueError("Migrate the legacy results root before updating its catalog")
    codes = load_codes(root)
    seen = set()
    for path in sorted(root.glob("*/*/*/*/*/*/run.json")):
        record = json.loads(path.read_text())
        rid = record["run_id"]
        if not re.fullmatch(r"R[1-9][0-9]*", rid) or rid in seen:
            raise ValueError(f"Invalid or duplicate run ID {rid} in {path}")
        if path.parent.relative_to(root) != run_path(record["configuration"], codes):
            raise ValueError(f"Run configuration disagrees with {path}")
        seen.add(rid)
        yield path.parent, record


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
        codes = load_codes(root)
        known = {}
        number = 0
        for folder, descriptor in entries(root):
            number = max(number, int(descriptor["run_id"][1:]))
            signature = json.dumps(descriptor["configuration"], sort_keys=True)
            if signature in known:
                raise ValueError(f"Duplicate configuration in {folder} and {known[signature]}")
            known[signature] = folder
        selected = []
        for config in configs:
            key = json.dumps(config, sort_keys=True)
            if key not in known:
                number += 1
                rid = f"R{number}"
                folder = root / run_path(config, codes, register=True)
                if not (root / "parameters.json").exists() or codes != load_codes(root):
                    write_json(root / "parameters.json", codes)
                folder.parent.mkdir(parents=True, exist_ok=True)
                if folder.exists():
                    raise FileExistsError(folder)
                with tempfile.TemporaryDirectory(dir=root) as work:
                    candidate = Path(work) / folder.name
                    candidate.mkdir()
                    write_json(candidate / "run.json", dict(run_id=rid, configuration=config,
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
                             "order", "field_checkpoints", "run_path"])
            for folder, record in sorted(entries(root), key=lambda item: int(item[1]["run_id"][1:])):
                config = record["configuration"]
                rid = record["run_id"]
                relative = folder.relative_to(root).as_posix()
                fields = sorted(p.name for p in folder.glob("*.h5") if not p.name.startswith("history_"))
                writer.writerow([rid, *(config[k] for k in
                    ("series", "dataset", "window", "object", "probe", "alpha", "beta", "order")), " ".join(fields), relative])
                file = folder / "metrics.json"
                for name, error in (json.loads(file.read_text()) if file.exists() else {}).items():
                    if name not in fields:
                        raise ValueError(f"Metric references missing field {folder / name}")
                    key = f"{rid}/{Path(name).stem}/relative_amplitude_error"
                    metrics[key] = error
                    metrics[key].attrs["checkpoint"] = f"{relative}/{name}"
