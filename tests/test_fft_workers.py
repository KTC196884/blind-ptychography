"""Detector Fourier worker validation."""
import unittest

from datasets import detector_fourier


class FFTWorkerTests(unittest.TestCase):
    def test_invalid_worker_count_is_rejected(self):
        for workers in (0,-1,True,1.5,'4'):
            with self.subTest(workers=workers), self.assertRaises(ValueError):
                detector_fourier.DetectorFourier((4,5),fft_workers=workers)


if __name__=='__main__':unittest.main()
