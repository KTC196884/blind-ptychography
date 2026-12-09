"""Write an initial object and its manifest entry on a prepared detector grid."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import h5py


def store_initial(path, name, obj, info):
    folder = path.parent
    lock = os.open(folder, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = folder / "metadata.json"
        metadata = json.loads(manifest.read_text())
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            staged = Path(tmp) / path.name
            key = "O0_" + name
            shutil.copyfile(path, staged)
            with h5py.File(staged, "r+") as fields:
                if key in fields:
                    del fields[key]
                fields.create_dataset(key, data=obj, compression="gzip", shuffle=True)
                keys = sorted(fields)
            with staged.open("rb") as f:
                metadata["objects_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
            info = dict(info, detector_window=folder.name)
            metadata["object_initializations"][name] = info
            metadata["object_keys"] = [k for k in keys if k.startswith("O0_")]
            staged_meta = Path(tmp) / manifest.name
            staged_meta.write_text(json.dumps(metadata, indent=2) + "\n")
            os.replace(staged, path)
            os.replace(staged_meta, manifest)
    finally:
        os.close(lock)
