import warnings
from types import SimpleNamespace
from unittest import mock

import numpy as np
from scipy import stats

import lsst.afw.image as afwImage
import lsst.utils.tests
from lsst.afw.cameraGeom.testUtils import DetectorWrapper
from lsst.pex.exceptions import LengthError

from pfs.drp.stella.cosmicray import CosmicRayConfig, CosmicRayConnections, CosmicRayTask, findSlowProtons
from pfs.drp.stella.cosmicray import gaussianMinimumStatistics, leaveOneOutMedian, minimumTailFactor
from pfs.drp.stella.cosmicray import nanMedian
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

    def addSaturated(self, x0, y0):
        """Add a narrow event whose core is saturated, and interpolated by ISR to zero

        Like the event at (3967, 52) in b1 of visit 156279, the unsaturated
        pixels are fainter than the core threshold.

        Returns the event and the saturated pixels.
        """
        blob = self.addBlob(x0, y0, 15000.0, 1.0)
        saturated = np.zeros(self.shape, dtype=bool)
        saturated[y0 - 1:y0 + 2, x0] = True
        saturated[y0, x0 - 1:x0 + 2] = True
        self.image[saturated] = 0.0
        return blob, saturated

    def testSaturatedBlobIsMasked(self):
        """A saturated event touching no CR is masked, whatever ISR interpolated into it"""
        blob, saturated = self.addSaturated(30, 30)
        clean = np.zeros(self.shape)
        self.assertEqual(self.find(clean=clean).sum(), 0)  # Too faint without the saturated pixels
        protons = self.find(clean=clean, saturated=saturated)
        self.assertTrue(np.all(protons[blob > 5*self.noise]))
        self.assertTrue(np.all(protons[saturated]))

    def testSaturatedEndOfTrack(self):
        """A track ending in a saturated blob is masked"""
        blob, saturated = self.addSaturated(30, 30)
        self.image[30, 33:45] += 5000.0
        self.crMask[30, 34:45] = True
        protons = self.find(saturated=saturated)
        self.assertTrue(np.all(protons[blob > 5*self.noise]))
        self.assertTrue(np.all(protons[self.crMask]))

    def testSaturatedEventOnTrace(self):
        """A saturated event on a moderately bright trace is masked, given the saturation level

        Its true peak is at least the saturation level, so it stands out from
        the trace, even though ISR interpolated it to less than the core
        threshold.
        """
        blob, saturated = self.addSaturated(30, 30)
        clean = np.zeros(self.shape)
        clean[:, 28:33] = 5000.0  # A trace
        self.assertEqual(self.find(clean=clean, saturated=saturated).sum(), 0)  # Floor is coreThreshold
        protons = self.find(clean=clean, saturated=saturated, saturationLevel=75000.0)
        self.assertTrue(np.all(protons[blob > 5*self.noise]))
        level = np.full(self.shape, np.nan)  # Unknown saturation level: falls back to coreThreshold
        self.assertEqual(self.find(clean=clean, saturated=saturated, saturationLevel=level).sum(), 0)

    def testLineSaturatedInOneExposure(self):
        """A bright line saturated in only one exposure is left alone

        The clean image is bright there, so the saturated pixels fail the
        contrast test, even though the line is brighter in this exposure.
        """
        clean = np.zeros(self.shape)
        clean[48:53, 10:90] = 60000.0
        saturated = np.zeros(self.shape, dtype=bool)
        saturated[50, 10:90] = True
        self.image[48:53, 10:90] += 3000.0
        self.assertEqual(self.find(clean=clean, saturated=saturated, saturationLevel=75000.0).sum(), 0)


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

    def testSaturatedEvent(self):
        """Pixels saturated in only one exposure can seed a slow proton"""
        rng = np.random.default_rng(12345)
        exposures = []
        for _ in range(2):
            exposure = afwImage.ExposureF(100, 100)
            exposure.setDetector(DetectorWrapper(name="b1", id=1).detector)
            exposure.image.array[:] = 1000.0 + rng.normal(0.0, np.sqrt(1000.0), (100, 100))
            exposure.variance.array[:] = 1000.0
            exposures.append(exposure)
        # Like the event at (3967, 52) in b1 of visit 156279: a narrow event, whose saturated core
        # ISR has interpolated to the background, leaving unsaturated pixels below the core threshold
        yy, xx = np.indices((100, 100))
        blob = 15000.0*np.exp(-0.5*((xx - 40)**2 + (yy - 50)**2))
        saturated = np.zeros((100, 100), dtype=bool)
        saturated[49:52, 40] = True
        saturated[50, 39:42] = True
        exposures[1].image.array[:] += blob
        exposures[1].image.array[saturated] = 1000.0  # Interpolated by ISR
        satBit = exposures[1].mask.getPlaneBitMask("SAT")
        exposures[1].mask.array[saturated] |= satBit
        for exp in exposures:
            exp.mask.array[0:5, 0:5] |= satBit  # Saturated in all exposures: not a CR
        CosmicRayTask(config=CosmicRayConfig(), name="cosmicray").run(exposures)
        crBit = exposures[1].mask.getPlaneBitMask("CR")
        self.assertTrue(np.all(exposures[1].mask.array[blob > 1000.0] & crBit))
        for exp in exposures:
            self.assertFalse(np.any(exp.mask.array[0:5, 0:5] & crBit))


class SaturationLevelTestCase(lsst.utils.tests.TestCase):
    """The saturation level of each pixel, in electrons"""

    def testOriginalGain(self):
        """The level uses the gains recorded by ISR, not the reset gains in the detector"""
        exposure = afwImage.ExposureF(8, 8)
        exposure.setDetector(DetectorWrapper(name="b1", id=1).detector)
        metadata = exposure.getMetadata()
        expected = np.empty((8, 8))
        for ii, amp in enumerate(exposure.getDetector()):
            gain = 1.1 + 0.01*ii
            metadata[f"PFS AMP{amp.getName()} GAIN ORIG"] = gain
            box = amp.getBBox()
            yy = slice(box.getMinY(), box.getMaxY() + 1)
            xx = slice(box.getMinX(), box.getMaxX() + 1)
            expected[yy, xx] = amp.getSaturation()*gain
        level = CosmicRayTask(config=CosmicRayConfig(), name="cosmicray").getSaturationLevel(exposure)
        np.testing.assert_allclose(level, expected)

    def testNoDetector(self):
        """Without a detector, the level is unknown"""
        level = CosmicRayTask(config=CosmicRayConfig(), name="cosmicray").getSaturationLevel(
            afwImage.ExposureF(8, 8)
        )
        self.assertTrue(np.all(np.isnan(level)))


def makeFlatExposures(num, detectorName="b1", level=1000.0, scales=None, seed=12345, size=200):
    """Make exposures of a flat field with Poisson-like noise"""
    rng = np.random.default_rng(seed)
    if scales is None:
        scales = np.ones(num)
    exposures = []
    for scale in scales:
        exposure = afwImage.ExposureF(size, size)
        exposure.setDetector(DetectorWrapper(name=detectorName, id=1).detector)
        mean = level*scale
        exposure.image.array[:] = mean + rng.normal(0.0, np.sqrt(mean), (size, size))
        exposure.variance.array[:] = mean
        exposures.append(exposure)
    return exposures


class CleanImageTestCase(lsst.utils.tests.TestCase):
    """The clean image and the noise normalisation"""

    def setUp(self):
        self.task = CosmicRayTask(config=CosmicRayConfig(), name="cosmicray")

    def testMinimumStatistics(self):
        """The statistics of the minimum of Gaussians match the analytic values for two"""
        mean, variance = gaussianMinimumStatistics((1.0, 1.0))
        self.assertFloatsAlmostEqual(mean, -1/np.sqrt(np.pi), atol=1.0e-6)
        self.assertFloatsAlmostEqual(variance, 1 - 1/np.pi, atol=1.0e-6)
        self.assertEqual(gaussianMinimumStatistics((2.0,)), (0.0, 2.0))
        # For two samples, only the mean variance matters
        mean, variance = gaussianMinimumStatistics((0.2, 1.8))
        self.assertFloatsAlmostEqual(mean, -1/np.sqrt(np.pi), atol=1.0e-6)
        self.assertFloatsAlmostEqual(variance, 1 - 1/np.pi, atol=1.0e-6)

    def testMinimumStatisticsUnequal(self):
        """The statistics of the minimum of Gaussians with unequal variances match a simulation"""
        variances = (0.3, 0.3, 2.4)
        rng = np.random.default_rng(54321)
        minimum = (rng.normal(size=(1000000, 3))*np.sqrt(variances)).min(axis=1)
        mean, variance = gaussianMinimumStatistics(variances)
        self.assertFloatsAlmostEqual(mean, np.mean(minimum), atol=3.0e-3)
        self.assertFloatsAlmostEqual(variance, np.var(minimum), rtol=3.0e-3)

    def testMinimumTailFactor(self):
        """The tail factor makes the tail of the difference from a minimum Gaussian"""
        self.assertEqual(minimumTailFactor(1.0, (5.0,)), 1.0)
        variance = 0.1
        others = (1.0, 1.0, 0.1)
        nSigma = 3.0
        factor = minimumTailFactor(variance, others, nSigma)
        self.assertGreater(factor, 1.1)
        mean, varMin = gaussianMinimumStatistics(others)
        rng = np.random.default_rng(54321)
        num = 4000000
        minimum = (rng.normal(size=(num, len(others)))*np.sqrt(others)).min(axis=1) - mean
        diff = rng.normal(0.0, np.sqrt(variance), num) - minimum
        sigma = factor*np.sqrt(variance + varMin)
        self.assertFloatsAlmostEqual(
            np.mean(diff > nSigma*sigma), stats.norm.sf(nSigma), rtol=0.05
        )

    def testDebiasedMinimum(self):
        """The clean image of a few exposures is unbiased, with the right variance"""
        for num in (2, 3, 4):
            exposures = makeFlatExposures(num, seed=num)
            clean = self.task.calculateCleanImage([exp.getMaskedImage() for exp in exposures])
            image = clean.image.image.array
            self.assertFloatsAlmostEqual(np.mean(image), 1000.0, atol=0.3, msg=f"num={num}")
            self.assertFloatsAlmostEqual(
                np.var(image), np.mean(clean.image.variance.array), rtol=0.03, msg=f"num={num}"
            )

    def testReferenceUnequalVariances(self):
        """The difference images are correctly normalised whatever the exposure times"""
        for scales in ([1.0, 10.0], [1.0, 1.0, 10.0], [1.0, 1.0, 10.0, 10.0], [1.0, 2.0, 5.0, 10.0]):
            exposures = makeFlatExposures(len(scales), scales=scales)
            clean = self.task.calculateCleanImage([exp.getMaskedImage() for exp in exposures])
            for ii, exp in enumerate(exposures):
                reference = self.task.calculateReference(clean, ii)
                self.assertEqual(reference.covariance, 0.0)
                self.assertTrue(reference.clip)
                scale = clean.scales[ii]
                diff = exp.image.array - scale*reference.image.image.array
                variance = exp.variance.array + scale**2*reference.image.variance.array
                chi = diff/np.sqrt(variance)/reference.tailFactor
                msg = f"scales={scales} index={ii}"
                self.assertFloatsAlmostEqual(np.mean(chi), 0.0, atol=0.02, msg=msg)
                # The variance is increased to make the tail Gaussian, so the core is narrower
                self.assertLess(np.std(chi), 1.02, msg=msg)
                self.assertGreater(np.std(chi), 0.7, msg=msg)
                self.assertLess(np.mean(chi > 3), 2*stats.norm.sf(3), msg=msg)  # Matched at 5 sigma, not 3
            self.task.run(exposures)
            crBit = exposures[0].mask.getPlaneBitMask("CR")
            numCr = sum(np.sum((exp.mask.array & crBit) != 0) for exp in exposures)
            self.assertLessEqual(numCr, 3, msg=f"scales={scales}")

    def testTailFactorUnequalPair(self):
        """The tail factor uses the actual variances, even when the minimum is of two images"""
        exposures = makeFlatExposures(3, scales=[1.0, 1.0, 10.0])
        clean = self.task.calculateCleanImage([exp.getMaskedImage() for exp in exposures])
        reference = self.task.calculateReference(clean, 0)  # Minimum of a short and a long exposure
        others = clean.typical[1:]/np.mean(clean.typical[1:])
        target = clean.typical[0]/np.mean(clean.typical[1:])
        expected = minimumTailFactor(float(f"{target:.3g}"), tuple(float(f"{oo:.3g}") for oo in others))
        self.assertGreater(expected, 1.1)
        self.assertFloatsAlmostEqual(reference.tailFactor, expected, atol=1.0e-12)

    def testExtremeVarianceRatio(self):
        """Exposures with very different variances don't crash the statistics"""
        exposures = makeFlatExposures(4, scales=[1.0, 1.0, 1.0, 5000.0])
        clean = self.task.calculateCleanImage([exp.getMaskedImage() for exp in exposures])
        for ii in range(len(exposures)):
            reference = self.task.calculateReference(clean, ii)
            self.assertTrue(np.all(np.isfinite(reference.tailFactor)))
            self.assertTrue(np.all(np.isfinite(reference.image.variance.array)))

    def testMedianCovarianceExcluded(self):
        """An exposure doesn't covary with the median where it was left out of it"""
        exposures = makeFlatExposures(5)
        bad = exposures[0].mask.getPlaneBitMask("BAD")
        exposures[0].mask.array[10, 20] |= bad
        clean = self.task.calculateCleanImage([exp.getMaskedImage() for exp in exposures])
        self.assertTrue(clean.useMedian)
        reference = self.task.calculateReference(clean, 0)
        self.assertEqual(reference.covariance[10, 20], 0.0)
        self.assertFloatsAlmostEqual(reference.covariance[11, 20], 2/np.pi, atol=1.0e-12)
        self.assertFloatsAlmostEqual(self.task.calculateReference(clean, 1).covariance[10, 20], 2/np.pi,
                                     atol=1.0e-12)

    def testMaskedPixelsExcluded(self):
        """A masked pixel in one exposure doesn't make a CR in the others"""
        exposures = makeFlatExposures(2)
        bad = exposures[0].mask.getPlaneBitMask("BAD")
        exposures[0].image.array[100, 50:53] = -5000.0  # A garbage value, as ISR may leave in a BAD pixel
        exposures[0].mask.array[100, 50:53] |= bad
        exposures[0].mask.array[0:5, 0:5] |= bad
        exposures[1].mask.array[0:5, 0:5] |= bad  # Masked in all: still used
        clean = self.task.calculateCleanImage([exp.getMaskedImage() for exp in exposures])
        self.assertTrue(np.all(clean.image.image.array[100, 50:53] > 900.0))
        self.assertTrue(np.all(np.isfinite(clean.image.image.array[0:5, 0:5])))
        self.task.run(exposures)
        crBit = exposures[1].mask.getPlaneBitMask("CR")
        self.assertFalse(np.any(exposures[1].mask.array[100, 50:53] & crBit))

    def testIsrCrsRestored(self):
        """CRs flagged by ISR (on the H4RGs) are kept in the mask"""
        exposures = makeFlatExposures(2, detectorName="n1")
        crBit = exposures[0].mask.getPlaneBitMask("CR")
        exposures[0].mask.array[30, 40] |= crBit
        result = self.task.run(exposures)
        self.assertTrue(result.masks[0].array[30, 40] & crBit)
        self.assertFalse(result.masks[1].array[30, 40] & crBit)

    def testChiRmsMixedExposureTimes(self):
        """The noise normalisation is unity for correct variances, whatever the exposure times"""
        exposures = makeFlatExposures(4, scales=[1.0, 1.0, 4.8, 4.8])
        config = CosmicRayConfig()
        config.statisticsRowStep = 1  # These images are small: use all the pixels
        task = CosmicRayTask(config=config, name="cosmicray")
        clean = task.calculateCleanImage([exp.getMaskedImage() for exp in exposures])
        self.assertFloatsAlmostEqual(task.calculateChiRms(exposures, clean), 1.0, atol=0.02)


def makeTraceExposures(levels, detectorName="b1", seed=54321, size=200, readNoise=3.0):
    """Make exposures with fiber-like structure across the columns

    An exposure with a negative level is illuminated differently (as by a
    different lamp, e.g. the IIS quartz in a group of PFI quartzes): its
    traces are shifted by half their spacing, and its level is ``-level``, so
    it isn't a scaled copy of the others.
    """
    rng = np.random.default_rng(seed)
    xx = np.arange(size)
    traces = 1.0 + 0.9*np.cos(2*np.pi*xx/8.0)  # From 0.1 to 1.9
    shifted = 1.0 - 0.9*np.cos(2*np.pi*xx/8.0)
    exposures = []
    for level in levels:
        exposure = afwImage.ExposureF(size, size)
        exposure.setDetector(DetectorWrapper(name=detectorName, id=1).detector)
        mean = np.broadcast_to(level*traces if level > 0 else -level*shifted, (size, size))
        variance = mean + readNoise**2
        exposure.image.array[:] = mean + rng.normal(0.0, 1.0, (size, size))*np.sqrt(variance)
        exposure.variance.array[:] = variance
        exposures.append(exposure)
    return exposures


class InconsistentExposureTestCase(lsst.utils.tests.TestCase):
    """An exposure that doesn't belong in its group (e.g., a flat with a different lamp)"""

    def setUp(self):
        self.task = CosmicRayTask(config=CosmicRayConfig(), name="cosmicray")

    def addCosmicRay(self, exposure):
        """Add a CR to an exposure, returning the affected pixels"""
        exposure.image.array[100, 60:64] += 20000.0
        return (slice(100, 101), slice(60, 64))

    def assertGroup(self, levels, odd):
        """Check that only the odd exposures are rejected, and no exposure is ruined

        Parameters
        ----------
        levels : `list` of `float`
            Lamp levels of the exposures; negative for an exposure illuminated
            differently (see `makeTraceExposures`).
        odd : `list` of `int`
            Indices of the exposures expected to be rejected.
        """
        exposures = makeTraceExposures(levels)
        clean = self.task.calculateCleanImage([exp.getMaskedImage() for exp in exposures])
        expected = np.zeros(len(levels), dtype=bool)
        expected[odd] = True
        np.testing.assert_array_equal(self.task.findInconsistentExposures(clean), expected)

        good = [ii for ii in range(len(levels)) if ii not in odd]
        target = good[0] if good else 0
        cr = self.addCosmicRay(exposures[target])
        # A CR found by ISR (as on the H4RGs) in each exposure, which must survive
        crBit = exposures[0].mask.getPlaneBitMask("CR")
        for exp in exposures:
            exp.mask.array[10, 10] |= crBit
        result = self.task.run(exposures)
        for ii, exp in enumerate(exposures):
            isCr = (exp.mask.array & crBit) != 0
            self.assertLess(isCr.mean(), 0.01, f"exposure {ii}")
            self.assertTrue(isCr[10, 10], f"exposure {ii}")
            if ii == target:
                self.assertTrue(np.all(isCr[cr]))
        # The scales line up with the exposures
        self.assertEqual(len(result.scales), len(levels))
        np.testing.assert_array_equal(np.isnan(result.scales), expected)
        self.assertEqual(result.image is None, not good)

    def testConsistentGroups(self):
        """Exposures with different levels (e.g., exposure times) are consistent"""
        for levels in ([1000.0, 1000.0], [1000.0, 4800.0], [1000.0, 1000.0, 4800.0, 4800.0],
                       [1000.0]*6):
            exposures = makeTraceExposures(levels)
            clean = self.task.calculateCleanImage([exp.getMaskedImage() for exp in exposures])
            self.assertFalse(np.any(self.task.findInconsistentExposures(clean)), levels)

    def testManyCosmicRays(self):
        """Lots of CRs (as in long exposures) don't make exposures inconsistent

        The CRs of each exposure also appear (negatively) in the comparison
        of the others with it, for small groups.
        """
        rng = np.random.default_rng(1234)
        for levels in ([1000.0, 1000.0], [1000.0, 1000.0, 1000.0], [1000.0]*6):
            exposures = makeTraceExposures(levels)
            size = exposures[0].getHeight()
            for exp in exposures:
                # Short thin tracks, in all directions, covering about 4% of the pixels
                for _ in range(300):
                    y0, x0 = rng.integers(0, size, 2)
                    angle = rng.uniform(0, np.pi)
                    tt = np.arange(6)
                    yy = np.clip(np.round(y0 + tt*np.sin(angle)).astype(int), 0, size - 1)
                    xx = np.clip(np.round(x0 + tt*np.cos(angle)).astype(int), 0, size - 1)
                    exp.image.array[yy, xx] += 5000.0
            clean = self.task.calculateCleanImage([exp.getMaskedImage() for exp in exposures])
            self.assertFalse(np.any(self.task.findInconsistentExposures(clean)), levels)

    def testSaturatedInAll(self):
        """Pixels saturated in all the exposures don't make exposures with different levels inconsistent"""
        exposures = makeTraceExposures([1000.0, 4800.0])
        satBit = exposures[0].mask.getPlaneBitMask("SAT")
        for exp in exposures:
            exp.image.array[50:80, 50:80] = 10000.0  # About 2% of the pixels
            exp.mask.array[50:80, 50:80] |= satBit
        clean = self.task.calculateCleanImage([exp.getMaskedImage() for exp in exposures])
        self.assertFalse(np.any(self.task.findInconsistentExposures(clean)))
        reference = self.task.calculateReference(clean, 0)
        psf = self.task.config.modelPsf.apply()
        self.assertTrue(self.task.findCosmicRays(
            exposures[0].getMaskedImage(), psf, reference.image, clean.scales[0], 1.0, clip=reference.clip
        ))

    def testSingleExposure(self):
        """A single exposure gets the single-exposure search, and keeps the CRs found by ISR"""
        exposure = makeTraceExposures([1000.0])[0]
        cr = self.addCosmicRay(exposure)
        crBit = exposure.mask.getPlaneBitMask("CR")
        exposure.mask.array[10, 10] |= crBit  # Found by ISR
        result = self.task.run([exposure])
        isCr = (exposure.mask.array & crBit) != 0
        self.assertTrue(np.all(isCr[cr]))
        self.assertTrue(isCr[10, 10])
        self.assertTrue(np.all(np.isnan(result.scales)))
        self.assertIsNone(result.image)

    def testNoCosmicRayResult(self):
        """The result has scales and image even when no CR removal is done"""
        config = CosmicRayConfig()
        config.doCosmicRay = False
        result = CosmicRayTask(config=config, name="cosmicray").run(makeTraceExposures([1000.0, 1000.0]))
        self.assertEqual(len(result.scales), 2)
        self.assertTrue(np.all(np.isnan(result.scales)))
        self.assertIsNone(result.image)

    def testGroupSearchFailure(self):
        """An exposure whose group search fails gets the single-exposure search and a NaN scale"""
        exposures = makeTraceExposures([1000.0, 1000.0, 1000.0])
        original = self.task.findCosmicRays
        calls = []

        def findCosmicRays(image, *args, **kwargs):
            calls.append(image)
            return False if len(calls) == 2 else original(image, *args, **kwargs)

        with mock.patch.object(self.task, "findCosmicRays", side_effect=findCosmicRays), \
                mock.patch.object(self.task, "runSingle") as runSingle:
            result = self.task.run(exposures)
        self.assertEqual(runSingle.call_count, 1)
        self.assertIs(runSingle.call_args.args[0], exposures[1])
        np.testing.assert_array_equal(np.isnan(result.scales), [False, True, False])
        self.assertIsNotNone(result.image)

    def testSingleSearchFailure(self):
        """A failure of the single-exposure CR search doesn't fail the group"""
        exposures = makeTraceExposures([1000.0, -100.0])
        crBit = exposures[0].mask.getPlaneBitMask("CR")
        exposures[1].mask.array[10, 10] |= crBit  # Found by ISR
        with mock.patch.object(self.task.repair, "run", side_effect=LengthError("Too many CR pixels")):
            self.task.run(exposures)
        self.assertEqual(((exposures[0].mask.array & crBit) != 0).sum(), 0)
        self.assertEqual(((exposures[1].mask.array & crBit) != 0).sum(), 1)

    def testOddInMedianGroup(self):
        """An odd exposure in a group large enough for the median"""
        self.assertGroup([1000.0]*6 + [-100.0], [6])

    def testOddInMinimumGroup(self):
        """An odd exposure in a group small enough for the minimum"""
        self.assertGroup([1000.0, 1000.0, 1000.0, -100.0], [3])

    def testOddFirst(self):
        """The odd exposure's place in the group doesn't matter"""
        self.assertGroup([-100.0, 1000.0, 1000.0, 1000.0], [0])

    def testOddAsBright(self):
        """An odd exposure is found even if it is as bright as the others"""
        self.assertGroup([1000.0, 1000.0, 1000.0, -1000.0], [3])

    def testOddPair(self):
        """With a pair we can't tell which is at fault, so both are treated on their own"""
        self.assertGroup([1000.0, -100.0], [0, 1])

    def testLeaveOneOutMedian(self):
        """The median of the other images matches numpy's, with NaNs and ties"""
        rng = np.random.default_rng(2066)
        for num in (2, 3, 4, 5, 7):
            values = rng.normal(0.0, 1.0, (num, 30, 40))
            values[:, 0, :] = np.round(values[:, 0, :])  # Ties
            values[rng.random(values.shape) < 0.3] = np.nan
            values[:, 1, 0] = np.nan  # No usable values at all
            values[1:, 1, 1] = np.nan  # Only image 0 usable
            median = leaveOneOutMedian(values)
            for ii in range(num):
                others = np.arange(num) != ii
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)  # All-NaN slices
                    expected = np.nanmedian(values[others], axis=0)
                np.testing.assert_allclose(median[ii], expected, rtol=0, atol=1.0e-12, err_msg=f"{num} {ii}")

    def testNanMedian(self):
        """The median matches numpy's nanmedian, with NaNs and ties"""
        rng = np.random.default_rng(2067)
        for num in (1, 2, 3, 4, 5, 7):
            values = rng.normal(0.0, 1.0, (num, 30, 40)).astype(np.float32)
            values[:, 0, :] = np.round(values[:, 0, :])  # Ties
            values[rng.random(values.shape) < 0.3] = np.nan
            values[:, 1, 0] = np.nan  # No usable values at all
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # All-NaN slices
                expected = np.nanmedian(values, axis=0)
            np.testing.assert_array_equal(nanMedian(values), expected, err_msg=f"{num}")

    def testRunawaySearchIsStopped(self):
        """A difference image with far too many pixels above threshold isn't searched"""
        exposures = makeTraceExposures([1000.0, 1000.0])
        clean = self.task.calculateCleanImage([exp.getMaskedImage() for exp in exposures])
        reference = self.task.calculateReference(clean, 0)
        crBit = exposures[0].mask.getPlaneBitMask("CR")
        exposures[0].mask.array[0, 0] |= crBit
        psf = self.task.config.modelPsf.apply()
        self.assertFalse(self.task.findCosmicRays(
            exposures[0].getMaskedImage(), psf, reference.image, clean.scales[0], 0.01, clip=reference.clip
        ))
        self.assertFalse(np.any(exposures[0].mask.array & crBit))
        self.assertTrue(self.task.findCosmicRays(
            exposures[0].getMaskedImage(), psf, reference.image, clean.scales[0], 1.0, clip=reference.clip
        ))


class VisitButler:
    """The two lookups `CosmicRayConnections.groupingAuto` makes, from a table

    Parameters
    ----------
    visits : `dict` [`int`, `tuple`]
        For each visit: its pfsDesignId, visit0, lamps and observation type.
    """

    def __init__(self, visits: dict[int, tuple[int, int, str, str]]):
        self.visits = visits

    def get(self, datasetType: str, instrument: str, visit: int) -> SimpleNamespace:
        """The visit's pfsConfig: only its design and visit0"""
        assert datasetType == "pfsConfig"
        pfsDesignId, visit0, _, _ = self.visits[visit]
        return SimpleNamespace(pfsDesignId=pfsDesignId, visit0=visit0)

    def query_dimension_records(self, element: str, instrument: str, visit: int) -> list[SimpleNamespace]:
        """The visit's record: only its lamps and observation type"""
        assert element == "visit"
        _, _, lamps, observationType = self.visits[visit]
        return [SimpleNamespace(lamps=lamps, observation_type=observationType)]


class GroupingAutoTestCase(lsst.utils.tests.TestCase):
    """Which visits the 'auto' grouping puts in one CR group.

    Darks taken during a night carry the loaded field's pfsConfig and no
    lamps, as the field's science exposures do. A dark's image is no model
    of a science exposure's, so the two must not share a group.
    """

    def setUp(self):
        self.connections = CosmicRayConnections(config=CosmicRayConfig())
        design, visit0 = 0x4055344DB4F47F6A, 155795
        self.butler = VisitButler({
            155796: (design, visit0, "", "science"),
            155797: (design, visit0, "", "science"),
            155798: (design, visit0, "", "dark"),
            155799: (design, visit0, "", "dark"),
        })

    def group(self) -> dict[int, int]:
        """Group the table's visits with the 'auto' algorithm"""
        return self.connections.groupingAuto("PFS", list(self.butler.visits), self.butler)

    def testDarksAreNotGroupedWithScience(self):
        groups = self.group()
        self.assertNotEqual(groups[155796], groups[155798])

    def testExposuresOfOneTypeAreGrouped(self):
        groups = self.group()
        self.assertEqual(groups[155796], groups[155797])
        self.assertEqual(groups[155798], groups[155799])


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    runTests(globals())
