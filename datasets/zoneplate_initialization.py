"""Zone-plate propagation and exact-pitch rectangular probe initialization.

Preserves the supplied legacy pupil, Fresnel kernel and odd-grid shifts.
The retained optical window is checked for absence of wrapped contributions.
Only sample-plane resampling is generalized; detector arrays are not cropped.
"""
import numpy as np
from scipy import fft
from scipy.io import loadmat


def matlab_fft(a):
    return fft.ifftshift(fft.fft2(fft.fftshift(a), workers=1))


def matlab_ifft(a):
    return fft.ifftshift(fft.ifft2(fft.fftshift(a), workers=1))


def _pair(value, *, integer=False):
    a = np.repeat(value, 2) if np.isscalar(value) else np.asarray(value)
    if np.shape(a) != (2,) or not np.isfinite(a).all() or np.any(a <= 0):
        raise ValueError("Expected a positive scalar or (row, column) pair")
    if integer and not np.equal(a, np.floor(a)).all():
        raise ValueError("Shape must contain integers")
    return np.asarray(a, dtype=int if integer else float)


def resample_optical_field(field, source_pixel_m, target_pixel_m, shape):
    """Evaluate the centered periodic Fourier interpolant at exact coordinates.

    Even-grid Nyquist coefficients are split between positive and negative
    frequencies, matching Fourier interpolation conventions. The source window
    is an optical working field, not a detector crop. No integer zoom-grid
    rounding or detector-derived adjustment of the probe shape is performed.
    """
    field = np.asarray(field, dtype=np.complex128)
    if field.ndim != 2 or not np.isfinite(field).all():
        raise ValueError("Optical field must be finite and two-dimensional")
    src = _pair(source_pixel_m)
    dst = _pair(target_pixel_m)
    size = _pair(shape, integer=True)
    source_shape = np.array(field.shape)
    coeff = fft.fftshift(fft.fft2(fft.ifftshift(field))) / field.size
    frequencies = []
    for axis, n in enumerate(source_shape):
        f = fft.fftshift(fft.fftfreq(int(n)))
        if n % 2 == 0:
            padding = [(0, 0), (0, 0)]
            padding[axis] = (0, 1)
            coeff = np.pad(coeff, padding)
            first = [slice(None), slice(None)]; first[axis] = 0
            last = [slice(None), slice(None)]; last[axis] = -1
            coeff[tuple(first)] *= .5
            coeff[tuple(last)] = coeff[tuple(first)]
            f = np.r_[f, .5]
        frequencies.append(f)
    coordinates = [(np.arange(n)-n//2)*d/s for n,d,s in zip(size,dst,src)]
    for coord, n in zip(coordinates, source_shape):
        if coord[0] < -n/2 or coord[-1] >= n/2:
            raise ValueError("Requested probe extends beyond the retained optical window")
    y = np.exp(2j*np.pi*np.outer(coordinates[0], frequencies[0]))
    x = np.exp(2j*np.pi*np.outer(coordinates[1], frequencies[1]))
    probe = (y @ coeff) @ x.T
    return probe


def pupil_from_mat(path):
    """Complete the missing caller: true rings are material, false rings vacuum.

    An explicit annular aperture prevents vacuum outside the lens or inside
    the central stop from becoming transparent when converting logical rings.
    The material/vacuum assignment is an assumption, not supplied caller code.
    """
    d = loadmat(path)
    rings = d['ZonePlate_with_CentralStop'].astype(bool)
    base = d['ZonePlate'].astype(bool)
    assert rings.shape == base.shape == (7153, 7153)
    # Infer the rasterized lens center from opposite extrema of its support.
    yy, xx = np.where(base)
    cy, cx = (int(yy.min())+int(yy.max()))/2, (int(xx.min())+int(xx.max()))/2
    del yy, xx
    dx = 200e-6 / 7153
    y = (np.arange(7153)-cy)*dx
    x = (np.arange(7153)-cx)*dx
    r2 = y[:, None]**2 + x[None, :]**2
    aperture = (r2 <= (50e-6)**2) & (r2 >= (15.1e-6)**2)
    transmission = complex(d['Complex_modulate'].item())
    pupil = np.zeros(rings.shape, dtype=np.complex64)
    pupil[aperture] = 1
    pupil[aperture & rings] = transmission
    return pupil, dict(pixel_size_m=dx, center_yx=[cy,cx],
                       diameter_m=100e-6, stop_diameter_m=30.2e-6,
                       transmission_real=transmission.real,
                       transmission_imag=transmission.imag,
                       pixel_size_source_text=str(d['Pixel_size'].item()),
                       material_polarity='logical true = material; false inside annulus = vacuum')



def make_probe(path, wavelength_m, dx_recon_m, n=448, *,
               reference_wavelength_m=.13e-9, design_focal_m=.043,
               design_defocus_m=.000586):
    """Return a unit-power probe on a scalar or rectangular target grid."""
    shape = _pair(n, integer=True)
    target_pitch = _pair(dx_recon_m)
    if (not np.isfinite([wavelength_m, reference_wavelength_m, design_focal_m, design_defocus_m]).all()
            or wavelength_m <= 0 or reference_wavelength_m <= 0
            or design_focal_m+design_defocus_m <= 0):
        raise ValueError("Invalid wavelength or optical propagation distance")
    pupil, metadata = pupil_from_mat(path)
    size = pupil.shape[0]
    dx = metadata['pixel_size_m']
    ratio = reference_wavelength_m/wavelength_m
    focal, defocus = design_focal_m*ratio, design_defocus_m*ratio
    z = focal+defocus
    # Bound the nonzero pupil before discarding the array for propagation.
    support = [np.flatnonzero(np.any(pupil != 0, axis=axis)) for axis in (1, 0)]
    lo = np.array([a[0] for a in support]); hi = np.array([a[-1] for a in support])
    nc = int(np.ceil(size/2)); start, stop = nc-75, nc+75
    linear_lo, linear_hi = start+(size+1)//2, stop-1+(size+1)//2
    kernel_lo, kernel_hi = linear_lo-hi, linear_hi-lo
    if np.any(kernel_lo < 0) or np.any(kernel_hi >= size):
        raise ValueError("Wrapped Fresnel terms can reach the retained optical field; use linear propagation")
    q = (np.arange(1, size+1)-7154/2-2.5)*dx
    phase = np.pi/(wavelength_m*z)*(q[:, None]**2+q[None, :]**2)
    kernel = np.exp(1j*phase).astype(np.complex64)
    del phase
    spectrum = matlab_fft(pupil)
    del pupil
    spectrum *= matlab_fft(kernel)
    del kernel
    propagated = matlab_ifft(spectrum)
    del spectrum
    central = propagated[start:stop, start:stop].copy()
    del propagated
    probe = resample_optical_field(central, dx, target_pitch, shape)
    probe /= np.linalg.norm(probe)
    metadata.update(
        reference_wavelength_m=reference_wavelength_m, design_focal_m=design_focal_m,
        design_defocus_m=design_defocus_m, wavelength_m=float(wavelength_m),
        focal_m=focal, defocus_m=defocus, propagation_distance_m=z,
        central_optical_window_shape=[150,150], optical_window_pixel_m=dx,
        optical_origin_index=[75,75], target_shape=shape.tolist(),
        target_pixel_yx_m=target_pitch.tolist(), achieved_pixel_yx_m=target_pitch.tolist(),
        relative_pixel_pitch_error_yx=[0.,0.],
        resampling='centered periodic Fourier interpolant evaluated at exact physical target coordinates; symmetric even-grid Nyquist splitting',
        propagation='sampled circular Fresnel convolution with legacy shifts; retained optical window certified free of wrapped terms',
        no_wrap_check=dict(pupil_support_inclusive_yx=np.column_stack([lo,hi]).tolist(),
                           required_kernel_indices_inclusive_yx=np.column_stack([kernel_lo,kernel_hi]).tolist(),
                           kernel_shape=[size,size], passed=True),
        amplitude_prefactor='omitted global propagation factor; replaced by one measured-energy scale')
    return probe, metadata
