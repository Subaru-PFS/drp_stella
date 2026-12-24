import numpy as np

import lsst.utils.tests
import lsst.geom
import lsst.afw.image

from pfs.drp.stella import FiberProfile
from pfs.drp.stella.fiberProfileSet import calculateRowWeights, meanRow, calculateEdgeSwaths
from pfs.drp.stella.tests.utils import runTests


class ProfileEdgeTestCase(lsst.utils.tests.TestCase):
    """Tests of the treatment of the edges of the detector in profiles (PIPE2D-2087)"""
    def testHold(self):
        """Rows beyond the outermost swaths use those swaths' profiles"""
        radius, oversample, height, width = 4, 5, 400, 32
        base = FiberProfile.makeGaussian(1.3, height, radius, oversample)
        rows = np.array([150.0, 200.0, 250.0])
        amplitude = np.array([0.95, 1.0, 1.05])
        profile = FiberProfile(radius, oversample, rows, np.array([aa*base.profiles[0] for aa in amplitude]))
        trace = profile.makeFiberTrace(lsst.geom.Extent2I(width, height),
                                       lambda yy: np.full_like(yy, 15.3, dtype=float), 1)
        rowSum = trace.trace.image.array.sum(axis=1)
        ref = rowSum[200]
        self.assertFloatsAlmostEqual(rowSum[:151]/ref, 0.95, rtol=1.0e-6)
        self.assertFloatsAlmostEqual(rowSum[250:]/ref, 1.05, rtol=1.0e-6)
        self.assertFloatsAlmostEqual(rowSum[175]/ref, 0.975, rtol=1.0e-6)

    def testMeanRow(self):
        """Swaths are assigned to the weighted mean row of the data that went into them"""
        weight = np.ones(400)
        self.assertEqual(meanRow(weight, 0, 100), 49.5)
        weight[:50] = 0.0  # e.g., masked rows
        self.assertEqual(meanRow(weight, 0, 100), 74.5)
        weight[:] = 0.0
        self.assertEqual(meanRow(weight, 0, 100), 49.5)  # no data: middle of the swath

    def testRowWeights(self):
        """Row weights count unmasked fibers by flux, limiting outliers"""
        height, width = 100, 20
        image = lsst.afw.image.MaskedImageF(width, height)
        image.image.array[:] = 1.0
        image.mask.array[:] = 0
        bad = image.mask.getPlaneBitMask("BAD")
        image.mask.array[10:20, 5] = bad
        centers = np.array([np.full(height, 5.2), np.full(height, 12.7)])
        norm = np.array([np.full(height, 100.0), np.full(height, 200.0)])
        norm[1, 50] = 1.0e6  # outlier: limited to 10 times the median
        weight = calculateRowWeights([image], [centers], [norm], bad)
        self.assertFloatsEqual(weight[:10], 300.0)
        self.assertFloatsEqual(weight[10:20], 200.0)  # first fiber masked
        self.assertFloatsEqual(weight[50], 2100.0)

    def checkSwaths(self, swaths, rowWeight, minWeight, regularWeight, minLength):
        """Check that additional swaths are heavy enough, long enough and interleaved by half"""
        for yMin, yMax in swaths:
            self.assertGreaterEqual(rowWeight[yMin:yMax].sum(), minWeight*regularWeight*(1 - 1.0e-12))
            self.assertGreaterEqual(yMax - yMin, minLength)
        for (min1, max1), (min2, max2) in zip(swaths[:-1], swaths[1:]):
            self.assertLess(min1, min2)
            self.assertLess(min2, max1)  # overlapping

    def testEdgeSwathsUniform(self):
        """With uniform flux, the additional swaths have the target weight"""
        height = 1000
        bounds = np.linspace(0, height - 1, 8, dtype=int)
        rowWeight = np.ones(height)
        low, high = calculateEdgeSwaths(rowWeight, bounds, 0.25, 0.1, 20)
        regular = np.median([rowWeight[a:b].sum() for a, b in zip(bounds[:-2], bounds[2:])])
        self.assertGreater(len(low), 1)
        self.assertGreater(len(high), 1)
        self.checkSwaths(low, rowWeight, 0.25, regular, 20)
        self.checkSwaths(high, rowWeight, 0.25, regular, 20)
        self.assertLess(low[-1][1], bounds[1] + 1)
        self.assertGreaterEqual(low[0][0], bounds[0])
        self.assertGreaterEqual(high[0][0], bounds[-2])
        self.assertLessEqual(high[-1][1], bounds[-1])

    def testEdgeSwathsFaint(self):
        """Additional swaths stop at faint rows, and get longer as the flux falls"""
        height = 1000
        bounds = np.linspace(0, height - 1, 8, dtype=int)
        rows = np.arange(height)
        rowWeight = np.clip(rows/40.0, 0.0, 1.0)  # rises from 0 at row 0 to 1 at row 40
        low, _ = calculateEdgeSwaths(rowWeight, bounds, 0.25, 0.1, 20)
        self.assertGreater(len(low), 1)
        self.assertGreaterEqual(min(yMin for yMin, _ in low), 4)  # rows below 4 have < 0.1 of the median
        lengths = [yMax - yMin for yMin, yMax in low]
        self.assertGreater(lengths[0], lengths[-1])  # outer swaths are longer

    def testEdgeSwathsDark(self):
        """No additional swaths if the edges are dark, or there's no weight"""
        height = 1000
        bounds = np.linspace(0, height - 1, 8, dtype=int)
        rowWeight = np.ones(height)
        rowWeight[:bounds[1]] = 0.0
        low, high = calculateEdgeSwaths(rowWeight, bounds, 0.25, 0.1, 20)
        self.assertEqual(low, [])
        self.assertGreater(len(high), 1)
        self.assertEqual(calculateEdgeSwaths(np.zeros(height), bounds, 0.25), ([], []))


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    runTests(globals())
