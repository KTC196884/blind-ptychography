"""Zone-plate probe construction shared by dataset preparation and optical experiments."""
import hashlib
from pathlib import Path

import numpy as np

from datasets.detector_fourier import DetectorFourier
from datasets.illuminated_zoneplate import IlluminatedZonePlate


GAUSSIAN_KEY = "P0_D80_d36_z600_w50"
GAUSSIAN_OPTICS = dict(outer_diameter_um=80., central_stop_diameter_um=36.,
                       defocus_um=600., gaussian_radius_um=50., illumination="Gaussian")


def optics_path(meta):
    canonical, digest = next((Path(p), h) for p, h in meta["source_hashes"].items()
                             if p.endswith("Zoneplate_9keV_100um.mat"))
    for path in (Path.home()/"Downloads"/canonical.name, canonical):
        if path.is_file():
            with path.open("rb") as fp:
                if hashlib.file_digest(fp, "sha256").hexdigest() == digest:
                    return path
    raise FileNotFoundError("Missing the matching zone-plate MAT file")


class PupilGrid:
    """Clip the shared measured-model pupil; keep its zone pattern and material constants."""
    def __init__(self, meta):
        geo = meta["initialization"]
        self.nominal_um = 1e6 * geo["defocus_m"]
        self.lens = IlluminatedZonePlate(optics_path(meta), meta["wavelength_m"],
                                         geo["propagation_distance_m"], meta["object_pixel_yx_m"],
                                         meta["probe_shape"], 1.)
        self.original = self.lens.pupil
        self.radius_um = 1e6 * self.lens.radius_m
        ry, rx = self.lens.radial2
        self.r2 = (ry[:, None] + rx) * self.radius_um**2
        self.geometry = None

    def field(self, outer_um, stop_um, defocus_um, width_um):
        if self.geometry != (outer_um, stop_um):
            if outer_um > 2*self.radius_um or stop_um < 30.2 or stop_um >= outer_um:
                raise ValueError("The source bitmap can only be trimmed")
            mask = (self.r2 <= (outer_um/2)**2) & (self.r2 >= (stop_um/2)**2)
            self.lens.pupil = np.where(mask, self.original, 0)
            self.geometry = (outer_um, stop_um)
        a = (self.radius_um/width_um)**2
        return self.lens.field(a, dz_um=defocus_um-self.nominal_um)[0]


def gaussian_probe(meta, valid_counts, measured_energy):
    optics = GAUSSIAN_OPTICS
    field = PupilGrid(meta).field(optics["outer_diameter_um"], optics["central_stop_diameter_um"],
                                  optics["defocus_um"], optics["gaussian_radius_um"])
    detector = DetectorFourier(field.shape, beam_center_y=meta["beam_center_y"],
                               beam_center_x=meta["beam_center_x"], fft_workers=2)
    predicted = np.sum(valid_counts * np.abs(detector.forward(field))**2)
    return field * np.sqrt(measured_energy / predicted)
