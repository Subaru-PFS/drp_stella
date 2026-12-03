import unittest

import numpy as np

import lsst.utils.tests
from lsst.geom import Point2D

import pfs.drp.stella.piffFix as piffFix
from pfs.drp.stella.images import calculateCentroid
from pfs.drp.stella.tests import runTests

try:
    import galsim
    import piff
    from lsst.meas.extensions.piff.piffPsf import PiffPsf
except ImportError:
    PiffPsf = None


def makePiffPsf(size: int, sigma: float = 1.5) -> "PiffPsf":
    """Make a PiffPsf with a constant circular Gaussian model

    Parameters
    ----------
    size : `int`
        Width and height of the PSF images.
    sigma : `float`
        Gaussian sigma (pix).

    Returns
    -------
    psf : `lsst.meas.extensions.piff.piffPsf.PiffPsf`
        PSF model.
    """
    interp = piff.Mean()
    interp.mean = np.array([sigma, 0.0, 0.0])  # sigma, g1, g2
    piffResult = piff.SimplePSF(piff.Gaussian(), interp)
    piffResult.wcs = {0: galsim.PixelScale(1.0)}
    piffResult.pointing = None
    piffResult.stars = []
    return PiffPsf(size, size, piffResult)


@unittest.skipIf(PiffPsf is None, "meas_extensions_piff is not available")
class PiffFixTestCase(lsst.utils.tests.TestCase):
    def setUp(self):
        self.halfIntegers = [Point2D(1000.5, 2000.0), Point2D(1000.0, 2000.5), Point2D(1000.5, 2000.5)]
        self.others = [Point2D(1000.0, 2000.0), Point2D(1000.4999, 2000.5001), Point2D(1000.7, 2000.2)]

    def assertCentered(self, psf, position, atol=1.0e-4):
        """Assert that the PSF image is centered on the position"""
        centroid = calculateCentroid(psf.computeImage(position))
        self.assertFloatsAlmostEqual(centroid.x, position.getX(), atol=atol)
        self.assertFloatsAlmostEqual(centroid.y, position.getY(), atol=atol)

    def testPatched(self):
        """The PSF image is centered on the position, for odd and even sizes"""
        self.assertIs(PiffPsf._doBBox, piffFix.piffBBox)
        for size in (25, 24):
            psf = makePiffPsf(size)
            for position in self.halfIntegers + self.others:
                with self.subTest(size=size, position=str(position)):
                    self.assertCentered(psf, position)
                    self.assertEqual(psf.computeImage(position).getDimensions(), psf.dimensions)

    def testUpstream(self):
        """The upstream bug is still present

        If this fails, the upstream bug has been fixed, and the monkey-patch
        in ``pfs.drp.stella.piffFix`` can be removed.
        """
        psf = makePiffPsf(25)
        PiffPsf._doBBox = piffFix._originalDoBBox
        try:
            centroid = calculateCentroid(psf.computeImage(Point2D(1000.5, 2000.5)))
        finally:
            PiffPsf._doBBox = piffFix.piffBBox
        self.assertFloatsAlmostEqual(
            centroid.x,
            1001.5,
            atol=1.0e-4,
            msg="The PiffPsf half-integer bug has been fixed upstream: remove pfs.drp.stella.piffFix",
        )


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    runTests(globals())
