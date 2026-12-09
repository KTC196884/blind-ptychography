"""Generate noiseless Cameraman diffraction on the 9880 grid, then crop the detector."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from scipy.ndimage import zoom

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from datasets.detector_fourier import DetectorFourier
from datasets.zoneplate_probes import GAUSSIAN_OPTICS, PupilGrid

REFERENCE = ROOT / "datasets/9880"
DATASET = ROOT / "datasets/cameraman"


def sample(obj, position, shape):
    row, col = np.floor(position).astype(int)
    fy, fx = position - (row, col)
    ny, nx = shape
    patch = np.zeros(shape, dtype=obj.dtype)
    for dy, wy in ((0, 1 - fy), (1, fy)):
        for dx, wx in ((0, 1 - fx), (1, fx)):
            if wy * wx:
                patch += wy * wx * obj[row+dy:row+dy+ny, col+dx:col+dx+nx]
    return patch


def full_simulation(folder, reference, measurements):
    optics = GAUSSIAN_OPTICS
    probe = PupilGrid(reference).field(optics['outer_diameter_um'], optics['central_stop_diameter_um'],
                                       optics['defocus_um'], optics['gaussian_radius_um'])
    with h5py.File(DATASET / 'object_source.h5') as source:
        image = source['object'][:]
    obj = zoom(image, np.array(reference['object_shape']) / image.shape, order=1)
    cy, cx = measurements['beam_center_yx'][:]
    detector = DetectorFourier(probe.shape, beam_center_y=cy, beam_center_x=cx)
    positions = measurements['positions'][:]
    mask = measurements['valid_mask']

    def predict(j):
        wave = probe * sample(obj, positions[j], probe.shape)
        return np.where(mask[j], np.abs(detector.forward(wave))**2, 0.)

    median_energy = float(np.median([predict(j).sum() for j in range(len(positions))]))
    if not np.isfinite(median_energy) or median_energy <= 0:
        raise ValueError("Invalid simulated median frame energy")
    probe /= np.sqrt(median_energy)
    with h5py.File(folder / 'truth.h5', 'w') as truth:
        truth['O_true'] = obj
        truth['P_true'] = probe
    for j in range(len(positions)):
        measurements['I'][j] = predict(j)
    return median_energy


def prepare_window(staging, window):
    folder = staging / window
    folder.mkdir()
    ref = REFERENCE / window
    reference = json.loads((ref / 'metadata.json').read_text())
    with h5py.File(ref / 'measurements.h5') as geometry, h5py.File(folder / 'measurements.h5', 'w') as output:
        for key in geometry:
            if key != 'I':
                geometry.copy(key, output)
        frames, height, width = geometry['I'].shape
        intensity = output.create_dataset('I', (frames, height, width), dtype='float64',
                                          chunks=(1, min(height, 256), min(width, 256)),
                                          shuffle=True, compression='gzip', compression_opts=1)
        if window == 'full':
            median_energy = full_simulation(folder, reference, output)
        else:
            y, x = geometry['window_origin_yx'][:]
            with h5py.File(staging / 'full/measurements.h5') as full:
                for j in range(frames):
                    intensity[j] = full['I'][j, y:y+height, x:x+width]

    shutil.copyfile(ref / 'objects.h5', folder / 'objects.h5')
    with h5py.File(ref / 'probes.h5') as src, h5py.File(folder / 'probes.h5', 'w') as dst:
        src.copy('P0', dst)

    meta = {k: reference[k] for k in ('intensity_shape', 'probe_shape', 'object_shape',
            'object_pixel_yx_m', 'beam_center_yx', 'detector_distance_m', 'wavelength_m',
            'detector_pixel_yx_m', 'raw_detector_shape', 'positions_convention', 'object_keys')}
    meta.update(scan='cameraman', window=window, frames=frames, geometry_source=f'../../9880/{window}',
                measurements_file='measurements.h5', objects_file='objects.h5', probes_file='probes.h5',
                probe_key='P0', probe_keys=['P0'], object_initializations={k.removeprefix('O0_'): {
                    'source_file': f'../../9880/{window}/objects.h5', 'source_key': k}
                    for k in meta['object_keys']},
                initial_probe=dict(source_file=f'../../9880/{window}/probes.h5', source_key='P0',
                                   outer_diameter_um=100., central_stop_diameter_um=30.2,
                                   illumination='uniform', scaling='exact copy'),
                truth_file='truth.h5' if window == 'full' else '../full/truth.h5',
                true_probe=dict(**GAUSSIAN_OPTICS, propagation='Fresnel', model='9880 zone plate'),
                noise_model='none', normalization='unit median full-frame valid intensity sum')
    if window == 'full':
        meta.update(raw_detector_origin_yx=reference['raw_detector_origin_yx'],
                    object_source='../object_source.h5', object_source_key='object',
                    object_resampling='endpoint-aligned bilinear interpolation of the complex field',
                    pre_normalization_median_energy=median_energy,
                    pupil_source_hashes={k:v for k,v in reference['source_hashes'].items() if k.endswith('.mat')})
    else:
        meta['window_origin_yx'] = reference['window_origin_yx']
    for p in folder.glob('*.h5'):
        with p.open('rb') as stream:
            meta[p.stem + '_sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
    (folder / 'metadata.json').write_text(json.dumps(meta, indent=2) + '\n')


def main():
    with TemporaryDirectory(dir=DATASET) as tmp:
        staging = Path(tmp)
        for window in ('full', '768', '448'):
            prepare_window(staging, window)
            print('Prepared', window, flush=True)
        for window in ('full', '768', '448'):
            target = DATASET / window
            target.mkdir(exist_ok=True)
            for p in (staging / window).iterdir():
                p.replace(target / p.name)


if __name__ == '__main__':
    main()
