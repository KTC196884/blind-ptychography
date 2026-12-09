"""Physical-coordinate checks for rectangular probe resampling."""
import unittest
import numpy as np
from scipy import fft,signal
from datasets.zoneplate_initialization import resample_optical_field


class ZoneplateResamplingTests(unittest.TestCase):
    def test_rectangular_anisotropic_grid_against_analytic_plane_wave(self):
        shape=(7,8);source=np.array([2.,3.]);target=np.array([.71,1.13]);out=(17,18)
        y=np.arange(shape[0])-shape[0]//2;x=np.arange(shape[1])-shape[1]//2
        field=np.exp(2j*np.pi*(2*y[:,None]/shape[0]-x[None,:]/shape[1]))
        result=resample_optical_field(field,source,target,out)
        yy=(np.arange(out[0])-out[0]//2)*target[0]/source[0]
        xx=(np.arange(out[1])-out[1]//2)*target[1]/source[1]
        expected=np.exp(2j*np.pi*(2*yy[:,None]/shape[0]-xx[None,:]/shape[1]))
        np.testing.assert_allclose(result,expected,atol=7e-15)

    def test_even_nyquist_is_split_symmetrically(self):
        shape=(6,8);out=(11,15);pitch=np.array(shape)/out
        y=np.arange(shape[0])-shape[0]//2;x=np.arange(shape[1])-shape[1]//2
        field=np.cos(np.pi*y[:,None])*np.cos(np.pi*x[None,:])
        result=resample_optical_field(field,1.,pitch,out)
        yy=(np.arange(out[0])-out[0]//2)*pitch[0]
        xx=(np.arange(out[1])-out[1]//2)*pitch[1]
        np.testing.assert_allclose(result,np.cos(np.pi*yy[:,None])*np.cos(np.pi*xx[None,:]),atol=3e-15)

    def test_matches_independent_scipy_fourier_resampling(self):
        rng=np.random.default_rng(31)
        for shape,out in [((6,8),(11,15)),((7,9),(13,17)),((6,8),(12,16))]:
            with self.subTest(shape=shape,out=out):
                field=rng.normal(size=shape)+1j*rng.normal(size=shape)
                reference=fft.fftshift(signal.resample(signal.resample(fft.ifftshift(field),out[0],axis=0),out[1],axis=1))
                result=resample_optical_field(field,1.,np.array(shape)/out,out)
                np.testing.assert_allclose(result,reference,atol=7e-15)

    def test_does_not_extrapolate_outside_optical_window(self):
        with self.assertRaises(ValueError):resample_optical_field(np.ones((8,8)),1.,1.,(20,20))


if __name__=='__main__':unittest.main()
