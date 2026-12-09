"""Independent detector-coordinate and adjoint checks."""
import unittest

import numpy as np

from datasets.detector_fourier import DetectorFourier


def direct_matrices(shape, center):
    """Quadrature at raw pixel frequencies k-b; no FFT or phase-ramp shortcut."""
    return tuple(np.exp(-2j*np.pi*np.outer(np.arange(n)-b, np.arange(n)-n//2)/n)/np.sqrt(n)
                 for n,b in zip(shape,center))


def direct(field, center):
    y,x=direct_matrices(field.shape[-2:],center)
    return y @ field @ x.T


class DetectorFourierTests(unittest.TestCase):
    def test_direct_dft_and_adjoint_for_rectangular_odd_even_fractional_centers(self):
        rng=np.random.default_rng(73)
        for shape in [(5,6),(4,7),(6,8)]:
            for center in [(0.,0.),(shape[0]-1.,shape[1]-1.),(1.25,2.7),tuple(n//2 for n in shape)]:
                with self.subTest(shape=shape,center=center):
                    a=rng.normal(size=shape)+1j*rng.normal(size=shape)
                    b=rng.normal(size=shape)+1j*rng.normal(size=shape)
                    op=DetectorFourier(shape,beam_center_y=center[0],beam_center_x=center[1])
                    y,x=direct_matrices(shape,center)
                    np.testing.assert_allclose(op.forward(a),y@a@x.T,atol=2e-14)
                    np.testing.assert_allclose(op.adjoint(b),y.conj().T@b@x.conj(),atol=2e-14)
                    np.testing.assert_allclose(op.adjoint(op.forward(a)),a,atol=2e-14)
                    np.testing.assert_allclose(np.vdot(op.forward(a),b),np.vdot(a,op.adjoint(b)),atol=3e-14)
                    np.testing.assert_allclose(np.linalg.norm(op.forward(a)),np.linalg.norm(a),atol=2e-14)
                    stacked=np.stack([a,2*a])
                    np.testing.assert_allclose(op.forward(stacked),np.stack([direct(a,center),2*direct(a,center)]),atol=3e-14)

    def test_masked_amplitude_gradient_matches_finite_difference(self):
        rng=np.random.default_rng(81);shape=(5,6)
        a=rng.normal(size=shape)+1j*rng.normal(size=shape)
        h=rng.normal(size=shape)+1j*rng.normal(size=shape)
        mask=rng.random(shape)>.3;target=rng.random(shape)
        op=DetectorFourier(shape,beam_center_y=.25,beam_center_x=4.6)
        z=op.forward(a)
        g=op.adjoint(np.where(mask,(abs(z)-target)*z/abs(z),0))
        def loss(x):return .5*np.sum((abs(direct(x,(.25,4.6)))[mask]-target[mask])**2)
        eps=1e-6
        finite=(loss(a+eps*h)-loss(a-eps*h))/(2*eps)
        np.testing.assert_allclose(finite,np.vdot(g,h).real,rtol=2e-8,atol=2e-8)

    def test_actual_full_detector_shapes_and_header_centers(self):
        for shape,centers in [((1065,1030),[(759,453),(251,347)]),
                              ((1080,1050),[(765,463),(257,357)])]:
            locations=[(0,0),(17,933),(532,515),(1064,1029)]
            values=[1+.7j,-.4+1.2j,.3-.2j,2-.5j]
            a=np.zeros(shape,complex)
            for ij,v in zip(locations,values):a[ij]=v
            for center in centers:
                with self.subTest(center=center):
                    op=DetectorFourier(shape,beam_center_y=center[0],beam_center_x=center[1])
                    # Independent analytic transform of four point sources over ALL detector pixels.
                    fy=(np.arange(shape[0])-center[0])/shape[0]
                    fx=(np.arange(shape[1])-center[1])/shape[1]
                    expected=np.zeros(shape,complex)
                    for (iy,ix),v in zip(locations,values):
                        expected+=v*np.exp(-2j*np.pi*(fy[:,None]*(iy-shape[0]//2)+fx[None,:]*(ix-shape[1]//2)))
                    expected/=np.sqrt(np.prod(shape))
                    actual=op.forward(a)
                    np.testing.assert_allclose(actual,expected,rtol=1e-10,atol=2e-13)
                    np.testing.assert_allclose(op.adjoint(actual),a,atol=2e-13)
                    # A spatially constant field peaks at the recorded zero-frequency pixel.
                    field=op.forward(np.ones(shape))
                    self.assertEqual(np.unravel_index(np.argmax(abs(field)),shape),center)

    def test_invalid_centers_are_rejected(self):
        for value in [True,np.nan,np.inf,-1,5,1j,[1],"1"]:
            with self.subTest(value=value),self.assertRaises(ValueError):
                DetectorFourier((5,6),beam_center_y=value)
        with self.assertRaises(ValueError):DetectorFourier((5,6)).forward(np.ones((6,5)))


if __name__=='__main__':unittest.main()
