import numpy as np

import lsst.afw.image as afwImage
import lsst.utils.tests
from lsst.afw.cameraGeom.testUtils import DetectorWrapper

from pfs.drp.stella.cosmicray import CosmicRayConfig, CosmicRayTask, findSlowProtons
from pfs.drp.stella.tests import runTests


def makeExposure(detectorName: str) -> afwImage.ExposureF:
    """Build a tiny exposure on a named detector, with no metadata"""
    exposure = afwImage.ExposureF(8, 8)
    exposure.setDetector(DetectorWrapper(name=detectorName, id=1).detector)
    return exposure


class CosmicRayConfigTestCase(lsst.utils.tests.TestCase):
    """The H4RG morphological CR pass is part of the default control surface.

    The up-the-ramp CR detector in ISR works one pixel at a time along the
    ramp, so it cannot use a CR's spatial footprint. The morphological pass
    is what supplies that, and it runs by default on the NIR arms too.
    """

    def testMorphologicalCRsOnByDefault(self):
        self.assertTrue(CosmicRayConfig().doH4MorphologicalCRs)

    def testNoMinimumReadsGate(self):
        """H4RG CR rejection no longer applies a minimum-reads threshold."""
        self.assertFalse(hasattr(CosmicRayConfig(), "crMinReadsH4"))


class CosmicRayNirTestCase(lsst.utils.tests.TestCase):
    """Which exposures reach the CR finder.

    The exposures here carry no metadata at all: a gate that consults the
    ramp header would raise rather than skip.
    """

    def setUp(self):
        self.config = CosmicRayConfig()
        self.exposure = makeExposure("n1")

    def makeTask(self):
        """Make a task whose single-exposure CR finder only records its calls"""
        task = CosmicRayTask(config=self.config, name="cosmicray")
        self.called = []
        task.runSingle = self.called.append
        return task

    def testNirIsRepairedByDefault(self):
        task = self.makeTask()
        task.run([self.exposure])
        self.assertEqual(self.called, [self.exposure])

    def testNirIsSkippedWhenMorphologicalCRsDisabled(self):
        self.config.doH4MorphologicalCRs = False
        task = self.makeTask()
        result = task.run([self.exposure])
        self.assertEqual(self.called, [])
        self.assertEqual(result.exposures, [self.exposure])

    def testNothingHappensWithoutDoCosmicRay(self):
        self.config.doCosmicRay = False
        task = self.makeTask()
        task.run([self.exposure])
        self.assertEqual(self.called, [])


class SlowProtonTestCase(lsst.utils.tests.TestCase):
    """Linking PSF-wide slow protons to the CRs found at their narrow ends"""

    def setUp(self):
        self.rng = np.random.default_rng(12345)
        self.shape = (100, 100)
        self.noise = 5.0
        self.image = self.rng.normal(0.0, self.noise, self.shape)
        self.variance = np.full(self.shape, self.noise**2)
        self.crMask = np.zeros(self.shape, dtype=bool)
        self.yy, self.xx = np.indices(self.shape)

    def addBlob(self, x0, y0, peak, width):
        blob = peak*np.exp(-0.5*((self.xx - x0)**2 + (self.yy - y0)**2)/width**2)
        self.image += blob
        return blob

    def find(self, **kwargs):
        config = CosmicRayConfig()
        kwargs.setdefault("coreThreshold", config.slowProtonCoreThreshold)
        kwargs.setdefault("linkThreshold", config.slowProtonLinkThreshold)
        kwargs.setdefault("nSigma", config.slowProtonNSigma)
        kwargs.setdefault("maxLink", config.slowProtonMaxLink)
        kwargs.setdefault("nGrow", config.slowProtonGrow)
        return findSlowProtons(self.image, self.variance, self.crMask, **kwargs)

    def testProtonIsMasked(self):
        """A bright blob whose narrow tail is a CR is masked entirely"""
        blob = self.addBlob(30, 30, 80000.0, 1.5)
        # A narrow tail, identified as a CR
        self.image[30, 33:40] += 5000.0
        self.crMask[30, 34:40] = True
        protons = self.find()
        self.assertTrue(np.all(protons[blob > 5*self.noise]))
        self.assertTrue(np.all(protons[self.crMask]))
        self.assertLess(protons.sum(), 200)

    def testNarrowTailIsNotBroadened(self):
        """The grow is not applied to the parts of the track already masked"""
        self.addBlob(30, 30, 80000.0, 1.5)
        self.image[30, 33:60] += 5000.0
        self.crMask[30, 34:60] = True
        protons = self.find()
        self.assertTrue(np.all(protons[30, 34:60]))
        self.assertFalse(np.any(protons[29, 40:60]))
        self.assertFalse(np.any(protons[31, 40:60]))

    def testUnconnectedBlobIsIgnored(self):
        """A bright blob not touching a CR is left alone"""
        self.addBlob(30, 30, 80000.0, 1.5)
        self.crMask[80, 80] = True
        self.assertEqual(self.find().sum(), 0)

    def testUnflaggedProtonIsMasked(self):
        """A bright blob touching no CR, on an empty clean image, is masked

        The CR finder misses very wide or saturated events entirely.
        """
        blob = self.addBlob(30, 30, 80000.0, 2.5)
        clean = np.zeros(self.shape)
        protons = self.find(clean=clean)
        self.assertTrue(np.all(protons[blob > 5*self.noise]))
        self.assertEqual(self.find().sum(), 0)  # Not without the clean image

    def testResidualIsIgnored(self):
        """A bright residual of a feature in the clean image is left alone"""
        blob = self.addBlob(30, 30, 30000.0, 2.5)
        clean = 10*blob  # residual is 10% of the clean image
        self.assertEqual(self.find(clean=clean).sum(), 0)

    def testFaintEventIsIgnored(self):
        """An ordinary CR, fainter than the core threshold, is left alone"""
        self.image[50, 40:50] += 8000.0
        self.crMask[49:52, 39:51] = True
        self.assertEqual(self.find().sum(), 0)

    def testNoLeakAlongTrace(self):
        """Linking into the faint wings is bounded

        An imperfectly-subtracted trace touching a proton must not be masked
        along its length.
        """
        self.addBlob(30, 30, 80000.0, 1.5)
        self.image[30, 33:40] += 5000.0
        self.crMask[30, 34:40] = True
        self.image[:, 28:33] += 200.0  # trace residual: significant, but not bright
        protons = self.find()
        self.assertTrue(np.all(protons[25:36, 30]))
        self.assertFalse(np.any(protons[:15, :]))
        self.assertFalse(np.any(protons[45:, :]))


class VarianceTestCase(lsst.utils.tests.TestCase):
    """Finding CRs in multiple exposures"""

    def testVarianceUnchanged(self):
        """Finding CRs doesn't modify the variance of the exposures"""
        rng = np.random.default_rng(12345)
        exposures = []
        for _ in range(2):
            exposure = afwImage.ExposureF(100, 100)
            exposure.setDetector(DetectorWrapper(name="b1", id=1).detector)
            exposure.image.array[:] = 1000.0 + rng.normal(0.0, np.sqrt(1000.0), (100, 100))
            exposure.variance.array[:] = 1000.0
            exposures.append(exposure)
        exposures[1].image.array[50:53, 40] += 5000.0
        variances = [exp.variance.array.copy() for exp in exposures]
        CosmicRayTask(config=CosmicRayConfig(), name="cosmicray").run(exposures)
        self.assertTrue(np.all(exposures[1].mask.array[50:53, 40] & exposures[1].mask.getPlaneBitMask("CR")))
        for exp, variance in zip(exposures, variances):
            np.testing.assert_array_equal(exp.variance.array, variance)


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    runTests(globals())
