import numpy as np

import lsst.utils.tests
import lsst.afw.math as afwMath
from lsst.afw.detection import GaussianPsf, Psf
from lsst.afw.image import ImageD
from lsst.geom import Box2I, Point2D

from pfs.drp.stella.convolvedPsf import ConvolvedPsf, correlateWithKernel
from pfs.drp.stella.images import calculateCentroid
from pfs.drp.stella.tests import runTests


def makeFixedKernel(array: np.ndarray) -> afwMath.FixedKernel:
    """Make an `lsst.afw.math.FixedKernel` from an array"""
    image = ImageD(array.shape[1], array.shape[0])
    image.array[:] = array
    return afwMath.FixedKernel(image)


def makeDeltaKernel(halfSize: int, dx: int = 0, dy: int = 0, value: float = 1.0) -> afwMath.FixedKernel:
    """Make a kernel that is a delta function, offset from the center"""
    array = np.zeros((2 * halfSize + 1, 2 * halfSize + 1))
    array[halfSize + dy, halfSize + dx] = value
    return makeFixedKernel(array)


def makeAsymmetricArray(halfSize: int, wingX: float = 2.0, wingY: float = 1.0) -> np.ndarray:
    """Make an asymmetric kernel array: a core with an offset wing"""
    offset = np.arange(-halfSize, halfSize + 1)
    xx, yy = np.meshgrid(offset, offset)
    array = np.exp(-0.5 * (xx**2 + yy**2) / 0.8**2)
    array += 0.3 * np.exp(-0.5 * ((xx - wingX) ** 2 + (yy - wingY) ** 2) / 1.5**2)
    return array / array.sum()


def makeSpatialKernel(halfSize: int) -> afwMath.LinearCombinationKernel:
    """Make a spatially-varying kernel, with a varying asymmetry"""
    basis = [
        makeFixedKernel(makeAsymmetricArray(halfSize, 0.0, 0.0)),
        makeFixedKernel(makeAsymmetricArray(halfSize, 2.0, 1.0)),
    ]
    spatial = afwMath.PolynomialFunction2D(1)
    kernel = afwMath.LinearCombinationKernel(basis, spatial)
    kernel.setSpatialParameters([[1.0, 0.0, 0.0], [0.0, 1.0e-3, 5.0e-4]])
    return kernel


class ConvolvedPsfTestCase(lsst.utils.tests.TestCase):
    def setUp(self):
        self.psf = GaussianPsf(25, 25, 1.5)
        self.positions = [Point2D(100.0, 200.0), Point2D(123.4, 456.7), Point2D(500.5, 50.2)]

    def assertImagesEqualInOverlap(self, image1, image2, atol=1.0e-12):
        """Assert that images are equal where they overlap, and zero elsewhere"""
        bbox = Box2I(image1.getBBox())
        bbox.include(image2.getBBox())
        expanded1 = ImageD(bbox)
        expanded1[image1.getBBox()].array[:] = image1.array
        expanded2 = ImageD(bbox)
        expanded2[image2.getBBox()].array[:] = image2.array
        self.assertFloatsAlmostEqual(expanded1.array, expanded2.array, atol=atol)

    def testDelta(self):
        """A delta function kernel gives the original PSF"""
        convolved = ConvolvedPsf(self.psf, makeDeltaKernel(3))
        for point in self.positions:
            self.assertImagesEqualInOverlap(convolved.computeImage(point), self.psf.computeImage(point))
            self.assertImagesEqualInOverlap(
                convolved.computeKernelImage(point), self.psf.computeKernelImage(point)
            )

    def testShiftedDelta(self):
        """A shifted delta function kernel gives the original PSF

        The shift in the kernel is the shift between the reference and the
        target, which is not part of the PSF.
        """
        kernel = makeDeltaKernel(5, 3, -2, value=2.5)  # The normalization is removed too
        convolved = ConvolvedPsf(self.psf, kernel)
        for point in self.positions:
            self.assertFloatsAlmostEqual(convolved.getKernelShift(point).getX(), 3.0, atol=1.0e-12)
            self.assertFloatsAlmostEqual(convolved.getKernelShift(point).getY(), -2.0, atol=1.0e-12)
            self.assertImagesEqualInOverlap(convolved.computeImage(point), self.psf.computeImage(point))

    def testAsymmetric(self):
        """An asymmetric, spatially varying kernel

        The PSF is the convolution, centered on the position, with unit sum.
        """
        kernel = makeSpatialKernel(6)
        convolved = ConvolvedPsf(self.psf, kernel)
        for point in self.positions:
            image = convolved.computeImage(point)
            self.assertFloatsAlmostEqual(image.array.sum(), 1.0, atol=1.0e-8)
            # The centroid is offset from the position by the same amount as the original PSF's (GaussianPsf
            # isn't exactly centered at sub-pixel positions).
            source = point + convolved.getKernelShift(point)
            original = calculateCentroid(self.psf.computeImage(source))
            centroid = calculateCentroid(image)
            self.assertFloatsAlmostEqual(centroid.x - point.getX(), original.x - source.getX(), atol=1.0e-6)
            self.assertFloatsAlmostEqual(centroid.y - point.getY(), original.y - source.getY(), atol=1.0e-6)

            # Same as the explicit correlation, at the shifted position
            expected = correlateWithKernel(self.psf.computeImage(source), kernel, source, normalize=True)
            self.assertImagesEqualInOverlap(image, expected)

            # It's wider than the original
            self.assertGreater(
                convolved.computeShape(point).getDeterminantRadius(),
                self.psf.computeShape(point).getDeterminantRadius(),
            )

            # The kernel image is realized at the nearest pixel center, and moved to the origin
            kernelImage = convolved.computeKernelImage(point)
            center = Point2D(np.round(point.getX()), np.round(point.getY()))
            source = center + convolved.getKernelShift(center)
            original = calculateCentroid(self.psf.computeImage(source))
            centroid = calculateCentroid(kernelImage)
            self.assertFloatsAlmostEqual(centroid.x, original.x - source.getX(), atol=1.0e-6)
            self.assertFloatsAlmostEqual(centroid.y, original.y - source.getY(), atol=1.0e-6)
            self.assertEqual(convolved.computeBBox(point), kernelImage.getBBox())

    def testPersistence(self):
        """Round trip through FITS"""
        kernel = makeSpatialKernel(6)
        convolved = ConvolvedPsf(self.psf, kernel)
        with lsst.utils.tests.getTempFilePath(".fits") as filename:
            convolved.writeFits(filename)
            copy = Psf.readFits(filename)
        self.assertIsInstance(copy, ConvolvedPsf)
        for point in self.positions:
            self.assertImagesEqualInOverlap(copy.computeImage(point), convolved.computeImage(point))

    def testErrors(self):
        """Bad inputs raise"""
        with self.assertRaises(TypeError):
            ConvolvedPsf(self.psf, np.ones((3, 3)))
        with self.assertRaises(TypeError):
            ConvolvedPsf(np.ones((3, 3)), makeDeltaKernel(3))
        with self.assertRaises(ValueError):
            ConvolvedPsf(self.psf, makeFixedKernel(np.ones((4, 4))))


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    runTests(globals())
