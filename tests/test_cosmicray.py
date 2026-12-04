import numpy as np

import lsst.afw.image as afwImage
import lsst.geom
import lsst.utils.tests
from lsst.afw.cameraGeom.testUtils import DetectorWrapper

from pfs.datamodel import TargetType
from pfs.drp.stella import SpectrumSet
from pfs.drp.stella.cosmicray import CosmicRayConfig, CosmicRayTask, binnedMedian, findSlowProtons
from pfs.drp.stella.fiberProfile import FiberProfile
from pfs.drp.stella.fiberProfileSet import FiberProfileSet
from pfs.drp.stella.synthetic import SyntheticConfig, makeSyntheticDetectorMap, makeSyntheticPfsConfig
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


class SkyChangeTestCase(lsst.utils.tests.TestCase):
    """Correcting the difference images for changes in the sky spectrum"""

    def setUp(self):
        self.rng = np.random.default_rng(12345)
        self.synth = SyntheticConfig()
        self.synth.width = 300
        self.synth.height = 600
        self.synth.separation = 10
        self.synth.fwhm = 1.8
        self.readnoise = 5.0
        self.detectorMap = makeSyntheticDetectorMap(self.synth)
        self.pfsConfig = makeSyntheticPfsConfig(self.synth, 12345, 1, fracSky=0.5)
        self.fiberProfiles = FiberProfileSet.makeEmpty(None)
        for fiberId in self.synth.fiberId:
            self.fiberProfiles[fiberId] = FiberProfile.makeGaussian(
                self.synth.fwhm/2.355, self.synth.height, 5, 1
            )
        self.fiberTraces = self.fiberProfiles.makeFiberTracesFromDetectorMap(self.detectorMap)

        # Sky spectrum: continuum plus two families of lines ("OH" and "O2") that vary independently
        rows = np.arange(self.synth.height)
        self.continuum = 200.0
        self.lines1 = np.zeros(self.synth.height)
        self.lines2 = np.zeros(self.synth.height)
        for ii, center in enumerate(range(15, self.synth.height - 15, 20)):
            lines = self.lines1 if ii % 2 == 0 else self.lines2
            lines += 20000.0*np.exp(-0.5*((rows - center)/0.7)**2)

    def makeExposure(self, factor2: float) -> afwImage.ExposureF:
        """Make an exposure of the sky, with the second family of lines scaled"""
        spectra = SpectrumSet(len(self.fiberTraces), self.synth.height)
        for spectrum, ft in zip(spectra, self.fiberTraces):
            spectrum.fiberId = ft.fiberId
            box = ft.trace.getBBox()
            norm = np.zeros(self.synth.height)
            norm[box.getMinY():box.getMaxY() + 1] = ft.trace.image.array.sum(axis=1)
            spectrum.flux[:] = (self.continuum + self.lines1 + factor2*self.lines2)*norm
        bbox = lsst.geom.Box2I(lsst.geom.Point2I(0, 0), self.synth.dims)
        image = spectra.makeImage(bbox, self.fiberTraces)
        exposure = afwImage.ExposureF(bbox)
        exposure.setDetector(DetectorWrapper(name="b1", id=1).detector)
        variance = np.clip(image.array, 0.0, None) + self.readnoise**2
        exposure.image.array[:] = image.array + self.rng.normal(0.0, 1.0, image.array.shape)*np.sqrt(variance)
        exposure.variance.array[:] = variance
        return exposure

    def findCRs(self, doCorrectSkyChange: bool, maskSky: bool = False, **kwargs) -> list[np.ndarray]:
        """Find CRs in a pair of exposures with different sky spectra

        A CR is added to the second exposure. If ``maskSky``, the sky fibers
        are masked as BAD. Further keyword arguments override the config.

        Returns the CR masks.
        """
        self.rng = np.random.default_rng(54321)
        exposures = [self.makeExposure(1.0), self.makeExposure(1.3)]
        exposures[1].image.array[100:103, 152] += 5000.0
        if maskSky:
            isSky = self.pfsConfig.targetType == int(TargetType.SKY)
            bad = exposures[0].mask.getPlaneBitMask("BAD")
            xx = np.arange(exposures[0].getWidth())
            for fiberId in self.pfsConfig.fiberId[isSky]:
                xCenter = self.detectorMap.getXCenter(fiberId)
                select = np.abs(xx[None, :] - xCenter[:, None]) < 5
                for exp in exposures:
                    exp.mask.array[select] |= bad
        config = CosmicRayConfig()
        config.doCorrectSkyChange = doCorrectSkyChange
        for name, value in kwargs.items():
            setattr(config, name, value)
        task = CosmicRayTask(config=config, name="cosmicray")
        task.run(
            exposures,
            pfsConfig=self.pfsConfig,
            fiberProfiles=self.fiberProfiles,
            detectorMap=self.detectorMap,
        )
        return [(exp.mask.array & exp.mask.getPlaneBitMask("CR")) != 0 for exp in exposures]

    def testSkyChange(self):
        """Residuals of a changing sky are masked unless we correct for them"""
        before = self.findCRs(False)
        after = self.findCRs(True)
        self.assertGreater(before[0].sum() + before[1].sum(), 1000)
        self.assertTrue(np.all(after[1][100:103, 152]))
        self.assertLess(after[0].sum(), 10)
        self.assertLess(after[1].sum(), 50)

    def testNoRejectionIterations(self):
        """The correction works without any fiber rejection"""
        after = self.findCRs(True, skyChangeIterations=0)
        self.assertTrue(np.all(after[1][100:103, 152]))
        self.assertLess(after[0].sum(), 10)
        self.assertLess(after[1].sum(), 50)

    def testMaskedSky(self):
        """If all the sky pixels are masked, we don't correct"""
        before = self.findCRs(False, maskSky=True)
        after = self.findCRs(True, maskSky=True)
        for bb, aa in zip(before, after):
            self.assertTrue(np.all(np.isfinite(aa)))
            np.testing.assert_array_equal(aa, bb)

    def testNoSkyFibers(self):
        """Without enough sky fibers, we don't correct"""
        self.pfsConfig.targetType[:] = int(TargetType.SCIENCE)
        before = self.findCRs(False)
        after = self.findCRs(True)
        self.assertGreater(after[0].sum() + after[1].sum(), 1000)
        self.assertEqual(after[0].sum() + after[1].sum(), before[0].sum() + before[1].sum())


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


class BinnedMedianTestCase(lsst.utils.tests.TestCase):
    """Medians in bins with equal numbers of points"""

    def testLeftovers(self):
        """Leftover points go into the last bin"""
        x = np.arange(11, dtype=float)[::-1]
        select = np.ones_like(x, dtype=bool)
        xMedian, yMedian = binnedMedian(x, 2*x, select, 4)
        np.testing.assert_array_equal(xMedian, [1.5, 7.0])
        np.testing.assert_array_equal(yMedian, 2*xMedian)

    def testSelect(self):
        """Only selected points are used"""
        x = np.arange(8, dtype=float)
        select = x % 2 == 0
        xMedian, _ = binnedMedian(x, x, select, 2)
        np.testing.assert_array_equal(xMedian, [1.0, 5.0])

    def testTooFew(self):
        """Fewer points than a bin give no bins"""
        x = np.arange(3, dtype=float)
        xMedian, yMedian = binnedMedian(x, x, np.ones_like(x, dtype=bool), 4)
        self.assertEqual(len(xMedian), 0)
        self.assertEqual(len(yMedian), 0)


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    runTests(globals())
