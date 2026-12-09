"""Unitary detector-plane Fourier transform with explicit zero-frequency coordinates."""
from functools import partial

import numpy as np
from scipy import fft

_AXES = (-2, -1)


def fft2c(field, workers=4):
    return fft.fftshift(fft.fft2(fft.ifftshift(field, axes=_AXES), axes=_AXES,
                                 norm='ortho', workers=workers), axes=_AXES)


def ifft2c(field, workers=4):
    return fft.fftshift(fft.ifft2(fft.ifftshift(field, axes=_AXES), axes=_AXES,
                                  norm='ortho', workers=workers), axes=_AXES)


class DetectorFourier:
    """Evaluate the centered DFT at detector coordinates relative to the beam center."""

    def __init__(self, shape, *, beam_center_y=None, beam_center_x=None,
                 forward=fft2c, backward=ifft2c, fft_workers=None):
        self.shape = tuple(shape)
        if len(self.shape) != 2 or any(isinstance(n, (bool, np.bool_)) or
                not isinstance(n, (int, np.integer)) or n <= 0 for n in self.shape):
            raise ValueError('Expected two positive integer dimensions')
        centers = []
        for n, value in zip(self.shape, (beam_center_y, beam_center_x)):
            value = n // 2 if value is None else value
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                    value, (int, float, np.integer, np.floating)) or not 0 <= value < n:
                raise ValueError('Invalid detector beam center')
            centers.append(float(value))
        self.beam_center_y, self.beam_center_x = centers
        if fft_workers is not None:
            if isinstance(fft_workers, (bool, np.bool_)) or not isinstance(
                    fft_workers, (int, np.integer)) or fft_workers <= 0:
                raise ValueError('Expected a positive integer worker count')
            forward = partial(forward, workers=fft_workers)
            backward = partial(backward, workers=fft_workers)
        self._forward, self._backward = forward, backward
        offsets = np.asarray(centers) - np.asarray(self.shape)//2
        self._ramp = None
        if np.any(offsets):
            y, x = [(np.arange(n)-n//2)/n for n in self.shape]
            self._ramp = np.exp(2j*np.pi*(offsets[0]*y[:, None]+offsets[1]*x))

    def _check_shape(self, field):
        if np.shape(field)[-2:] != self.shape:
            raise ValueError('Detector and field shapes differ')

    def forward(self, field):
        self._check_shape(field)
        return self._forward(field if self._ramp is None else field*self._ramp)

    def adjoint(self, field):
        self._check_shape(field)
        result = self._backward(field)
        return result if self._ramp is None else result*self._ramp.conj()
