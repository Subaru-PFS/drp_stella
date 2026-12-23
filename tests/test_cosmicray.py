from collections.abc import Sequence

import numpy as np

import lsst.afw.image as afwImage
import lsst.geom
import lsst.utils.tests
from lsst.afw.cameraGeom import Detector
from lsst.afw.cameraGeom.testUtils import DetectorWrapper

from pfs.drp.stella.cosmicray import CosmicRayConfig, CosmicRayTask, findSlowProtons
from pfs.drp.stella.tests import runTests


def makeDetector(
    bbox: lsst.geom.Box2I,
    name: str = "b1",
    saturations: Sequence[float] = (65000.0, 65000.0, 65000.0, 65000.0),
    gain: float = 1.0,
) -> Detector:
    """Build a detector whose amplifiers are vertical strips tiling ``bbox``

    The amplifiers of `DetectorWrapper` itself all share a bbox that hangs
    off the image, with zero saturation.

    Parameters
    ----------
    bbox : `lsst.geom.Box2I`
        Bounding box of the detector.
    name : `str`
        Name of the detector.
    saturations : sequence of `float`
        Saturation level (ADU) of each amplifier; also sets the number of
        amplifiers, which must divide the width of ``bbox``.
    gain : `float`
        Gain of all amplifiers.

    Returns
    -------
    detector : `lsst.afw.cameraGeom.Detector`
        The detector.
    """
    numAmps = len(saturations)
    width = bbox.getWidth()//numAmps
    assert width*numAmps == bbox.getWidth()
    builder = DetectorWrapper(name=name, id=1, numAmps=numAmps, bbox=bbox).detector.rebuild()
    for ii, (ampBuilder, saturation) in enumerate(zip(builder.getAmplifiers(), saturations)):
        corner = lsst.geom.Point2I(bbox.getMinX() + ii*width, bbox.getMinY())
        ampBuilder.setBBox(lsst.geom.Box2I(corner, lsst.geom.Extent2I(width, bbox.getHeight())))
        ampBuilder.setSaturation(saturation)
        ampBuilder.setGain(gain)
    return builder.finish()


def makeExposure(detectorName: str) -> afwImage.ExposureF:
    """Build a tiny exposure on a named detector, with no metadata"""
    exposure = afwImage.ExposureF(8, 8)
    exposure.setDetector(makeDetector(exposure.getBBox(), name=detectorName))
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

    def makeExposures(
        self, background: float = 1000.0, saturations: Sequence[float] = (65000.0,)*4
    ) -> list[afwImage.ExposureF]:
        """Make a pair of flat exposures with Poisson-like noise

        Parameters
        ----------
        background : `float`
            Background level (electrons).
        saturations : sequence of `float`
            Saturation level (ADU) of each amplifier; the gain is unity.

        Returns
        -------
        exposures : `list` of `lsst.afw.image.ExposureF`
            The exposures.
        """
        rng = np.random.default_rng(12345)
        exposures = []
        for _ in range(2):
            exposure = afwImage.ExposureF(100, 100)
            exposure.setDetector(makeDetector(exposure.getBBox(), saturations=saturations))
            exposure.image.array[:] = background + rng.normal(0.0, np.sqrt(background), (100, 100))
            exposure.variance.array[:] = background
            exposures.append(exposure)
        return exposures

    def addSaturatedEvent(
        self, exposure: afwImage.ExposureF, background: float, sigma: float = 1.0
    ) -> np.ndarray:
        """Add an event whose saturated core ISR has interpolated

        Like the event at (3967, 52) in b1 of visit 156279 (for ``sigma=1``):
        the saturated core is interpolated to the background, leaving
        unsaturated pixels below the core threshold.

        Parameters
        ----------
        exposure : `lsst.afw.image.ExposureF`
            Exposure to which to add the event; modified.
        background : `float`
            Background level (electrons), to which the core is interpolated.
        sigma : `float`
            Gaussian width of the event (pixels).

        Returns
        -------
        blob : `numpy.ndarray`
            The flux added for the event, before interpolating the core.
        """
        yy, xx = np.indices(exposure.image.array.shape)
        blob = 15000.0*np.exp(-0.5*((xx - 40)**2 + (yy - 50)**2)/sigma**2)
        saturated = blob > 9000.0  # For sigma=1, a cross of five pixels
        exposure.image.array[:] += blob
        exposure.image.array[saturated] = background  # Interpolated by ISR
        exposure.mask.array[saturated] |= exposure.mask.getPlaneBitMask("SAT")
        return blob

    def testVarianceUnchanged(self):
        """Finding CRs doesn't modify the variance of the exposures"""
        exposures = self.makeExposures()
        exposures[1].image.array[50:53, 40] += 5000.0
        variances = [exp.variance.array.copy() for exp in exposures]
        CosmicRayTask(config=CosmicRayConfig(), name="cosmicray").run(exposures)
        self.assertTrue(np.all(exposures[1].mask.array[50:53, 40] & exposures[1].mask.getPlaneBitMask("CR")))
        for exp, variance in zip(exposures, variances):
            np.testing.assert_array_equal(exp.variance.array, variance)

    def testSaturatedEvent(self):
        """Pixels saturated in only one exposure can seed a slow proton"""
        exposures = self.makeExposures()
        blob = self.addSaturatedEvent(exposures[1], 1000.0)
        satBit = exposures[1].mask.getPlaneBitMask("SAT")
        for exp in exposures:
            exp.mask.array[0:5, 0:5] |= satBit  # Saturated in all exposures: not a CR
        CosmicRayTask(config=CosmicRayConfig(), name="cosmicray").run(exposures)
        crBit = exposures[1].mask.getPlaneBitMask("CR")
        self.assertTrue(np.all(exposures[1].mask.array[blob > 1000.0] & crBit))
        for exp in exposures:
            self.assertFalse(np.any(exp.mask.array[0:5, 0:5] & crBit))

    def testSaturationLevel(self):
        """The detector's saturation level lets a saturated event stand out

        On a bright background, the core threshold alone doesn't exceed the
        minimum contrast, so the event is only found if the saturated pixels
        are taken to be at the saturation level. The event is wide enough that
        the morphological CR finder doesn't flag any of it (which would make it
        a seed regardless).
        """
        background = 3000.0
        config = CosmicRayConfig()
        self.assertLess(config.slowProtonCoreThreshold, config.slowProtonMinContrast*background)
        self.assertGreater(65000.0, 2*config.slowProtonMinContrast*background)
        for saturation, expectFound in ((65000.0, True), (np.nan, False)):
            with self.subTest(saturation=saturation):
                exposures = self.makeExposures(background, (saturation,)*4)
                blob = self.addSaturatedEvent(exposures[1], background, sigma=4.0)
                CosmicRayTask(config=config, name="cosmicray").run(exposures)
                crBit = exposures[1].mask.getPlaneBitMask("CR")
                found = (exposures[1].mask.array[blob > 1000.0] & crBit) != 0
                self.assertEqual(np.all(found), expectFound)
                self.assertEqual(np.any(found), expectFound)


class SaturationLevelTestCase(lsst.utils.tests.TestCase):
    """The saturation level of each pixel, in electrons"""

    def makeExposure(self, saturations: Sequence[float]) -> tuple[afwImage.ExposureF, np.ndarray]:
        """Make an 8x8 exposure with original gains recorded by ISR

        The detector gain (unity) differs from the original gains.

        Parameters
        ----------
        saturations : sequence of `float`
            Saturation level (ADU) of each amplifier.

        Returns
        -------
        exposure : `lsst.afw.image.ExposureF`
            The exposure.
        expected : `numpy.ndarray`
            Expected saturation level of each pixel (electrons).
        """
        exposure = afwImage.ExposureF(8, 8)
        exposure.setDetector(makeDetector(exposure.getBBox(), saturations=saturations))
        metadata = exposure.getMetadata()
        expected = np.full((8, 8), np.nan)
        for ii, amp in enumerate(exposure.getDetector()):
            gain = 1.1 + 0.01*ii
            metadata[f"PFS AMP{amp.getName()} GAIN ORIG"] = gain
            box = amp.getBBox()
            yy = slice(box.getMinY(), box.getMaxY() + 1)
            xx = slice(box.getMinX(), box.getMaxX() + 1)
            expected[yy, xx] = amp.getSaturation()*gain
        return exposure, expected

    def getSaturationLevel(self, exposure: afwImage.ExposureF) -> np.ndarray:
        """Return the saturation level of each pixel"""
        return CosmicRayTask(config=CosmicRayConfig(), name="cosmicray").getSaturationLevel(exposure)

    def testOriginalGain(self):
        """The level uses the gains recorded by ISR, not the reset gains in the detector"""
        exposure, expected = self.makeExposure((1000.0, 1100.0, 1200.0, 1300.0))
        self.assertTrue(np.all(np.isfinite(expected)))
        np.testing.assert_allclose(self.getSaturationLevel(exposure), expected)

    def testSubimage(self):
        """The level of a subimage, whose amplifiers extend beyond it"""
        exposure, expected = self.makeExposure((1000.0, 1100.0, 1200.0, 1300.0))
        for corner, extent in (((3, 2), (4, 5)), ((4, 0), (4, 8)), ((0, 0), (1, 1))):
            with self.subTest(corner=corner, extent=extent):
                box = lsst.geom.Box2I(lsst.geom.Point2I(*corner), lsst.geom.Extent2I(*extent))
                level = self.getSaturationLevel(afwImage.ExposureF(exposure, box))
                yy = slice(box.getMinY(), box.getMaxY() + 1)
                xx = slice(box.getMinX(), box.getMaxX() + 1)
                self.assertTrue(np.all(np.isfinite(expected[yy, xx])))
                np.testing.assert_allclose(level, expected[yy, xx])

    def testNanSaturation(self):
        """An amplifier without a saturation level has an unknown level"""
        exposure, expected = self.makeExposure((1000.0, np.nan, 1200.0, 1300.0))
        level = self.getSaturationLevel(exposure)
        self.assertTrue(np.all(np.isnan(level[:, 2:4])))
        self.assertTrue(np.all(np.isfinite(np.delete(level, [2, 3], axis=1))))
        np.testing.assert_allclose(level, expected)

    def testNoDetector(self):
        """Without a detector, the level is unknown"""
        level = CosmicRayTask(config=CosmicRayConfig(), name="cosmicray").getSaturationLevel(
            afwImage.ExposureF(8, 8)
        )
        self.assertTrue(np.all(np.isnan(level)))


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    runTests(globals())
