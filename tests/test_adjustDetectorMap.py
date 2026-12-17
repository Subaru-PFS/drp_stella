import logging
from types import SimpleNamespace
import lsst.log

import numpy as np

import lsst.utils.tests
from lsst.pipe.base import Struct
from lsst.geom import Box2D
import lsst.afw.image
from lsst.afw.display import Display
import lsst.log

from pfs.datamodel import CalibIdentity
from pfs.drp.stella.adjustDetectorMap import AdjustDetectorMapTask
from pfs.drp.stella.fitDetectorMap import FIT_STATISTICS, FittingError
from pfs.drp.stella.arcLine import ArcLineSet
from pfs.drp.stella.buildFiberProfiles import BuildFiberProfilesTask
from pfs.drp.stella.referenceLine import ReferenceLine, ReferenceLineSet, ReferenceLineStatus
from pfs.drp.stella.referenceLine import ReferenceLineSource
from pfs.drp.stella.synthetic import SyntheticConfig, makeSyntheticDetectorMap, makeSyntheticPfsConfig
from pfs.drp.stella.synthetic import makeSyntheticArc, makeSyntheticFlat, makeSpectrumImage, addNoiseToImage
from pfs.drp.stella.centroidLines import CentroidLinesTask
from pfs.drp.stella.centroidTraces import CentroidTracesTask
from pfs.drp.stella import PolynomialDistortion, SplinedDetectorMap
from pfs.drp.stella.OpticalModel import SlitModel, OpticsModel, DetectorModel
from pfs.drp.stella.OpticalModelDetectorMap import OpticalModelDetectorMap
from pfs.drp.stella.tests.utils import runTests, methodParameters
from pfs.drp.stella.utils.math import robustRms

display = None


def assertFitMetadata(testCase, task, results, lines):
    """Assert that the fit statistics are in the task metadata

    Parameters
    ----------
    testCase : `lsst.utils.tests.TestCase`
        Test case, for the assertions.
    task : `AdjustDetectorMapTask`
        Task that has been run.
    results : `lsst.pipe.base.Struct`
        Results of running the task.
    lines : `ArcLineSet`
        Line measurements given to the task.
    """
    metadata = task.metadata
    for prefix in ("fit", "reserved", "reservedAll", "final", "finalLines", "finalTraces"):
        for suffix in FIT_STATISTICS:
            testCase.assertIn(prefix + suffix, metadata)
    testCase.assertGreaterEqual(metadata["fitNumAvailable"], metadata["fitNumLines"])
    testCase.assertGreater(metadata["reservedNumLines"], 0)
    # fit* and reserved* describe the lines the task flagged as used and reserved
    used = (lines.status & ReferenceLineStatus.DETECTORMAP_USED) != 0
    reserved = (lines.status & ReferenceLineStatus.DETECTORMAP_RESERVED) != 0
    testCase.assertEqual(metadata["fitNumLines"], used.sum())
    # Outliers are rejected from the reserved lines' statistics
    testCase.assertEqual(metadata["reservedNumAvailable"], reserved.sum())
    testCase.assertLessEqual(metadata["reservedNumLines"], metadata["reservedNumAvailable"])
    # ... but not from reservedAll*
    testCase.assertGreaterEqual(metadata["reservedAllNumLines"], metadata["reservedNumLines"])
    testCase.assertLessEqual(metadata["reservedAllNumLines"], metadata["reservedNumAvailable"])
    # Reserved lines are never used
    testCase.assertFalse(np.any(used & reserved))
    # Lines and traces separately
    testCase.assertEqual(
        metadata["finalLinesNumLines"] + metadata["finalTracesNumLines"], metadata["finalNumLines"]
    )

    # The final statistics are those returned
    testCase.assertEqual(metadata["finalChi2"], results.chi2)
    testCase.assertEqual(metadata["finalDof"], results.dof)
    testCase.assertEqual(metadata["finalXRms"], results.xRms)
    testCase.assertEqual(metadata["finalNumLines"], results.selection.sum())

    species = metadata.getArray("speciesName")
    testCase.assertEqual(species, sorted(set(lines.description)))
    qaFiberId = metadata.getArray("qaFiberId")
    testCase.assertGreater(len(qaFiberId), 0)
    testCase.assertLessEqual(len(qaFiberId), task.config.qaNumFibers)
    testCase.assertEqual(qaFiberId, sorted(set(qaFiberId)))
    for suffix in FIT_STATISTICS:
        testCase.assertEqual(len(metadata.getArray("species" + suffix)), len(species))
        testCase.assertEqual(len(metadata.getArray("qaFiber" + suffix)), len(qaFiberId))
    # Each line is in exactly one species
    testCase.assertEqual(sum(metadata.getArray("speciesNumLines")), metadata["finalNumLines"])


class AdjustDetectorMapTestCase(lsst.utils.tests.TestCase):
    def setUp(self):
        """Construct a ``SplinedDetectorMap`` to play with"""
        self.synthConfig = SyntheticConfig()
        self.synthConfig.separation = 100  # Avoid having a fiber go down the middle
        self.minWl = 650.0
        self.maxWl = 950.0
        self.base = makeSyntheticDetectorMap(self.synthConfig, self.minWl, self.maxWl)
        self.metadata = 123456
        self.darkTime = 12345.6
        self.identity = CalibIdentity("2020-01-01", 5, "x", 12345)
        self.distorted = self.makeDistorted(1)

    def makeDistorted(self, order: int) -> OpticalModelDetectorMap:
        """Make a detectorMap with an inaccuracy to correct

        Parameters
        ----------
        order : `int`
            Order of the inaccuracy, which we will correct with
            `AdjustDetectorMapTask`: 0 for an offset, 1 for linear terms too.

        Returns
        -------
        distorted : `pfs.drp.stella.OpticalModelDetectorMap`
            DetectorMap with the inaccuracy.
        """
        distortionOrder = 5
        numCoeffs = PolynomialDistortion.getNumDistortionForOrder(distortionOrder)
        xDistortion = np.zeros(numCoeffs, dtype=float)
        yDistortion = np.zeros(numCoeffs, dtype=float)

        xDistortion[0] = 0.123
        yDistortion[0] = -0.321
        if order >= 1:
            xDistortion[1] = -0.123
            xDistortion[2] = 0.123
            yDistortion[1] = 0.321
            yDistortion[2] = -0.321

        distortion = PolynomialDistortion(
            distortionOrder, Box2D(self.base.bbox), np.concatenate((xDistortion, yDistortion))
        )

        visitInfo = lsst.afw.image.VisitInfo(darkTime=self.darkTime)
        metadata = lsst.daf.base.PropertyList()
        metadata.set("METADATA", self.metadata)

        return OpticalModelDetectorMap(
            SlitModel(self.base, [distortion]),
            OpticsModel(self.base),
            DetectorModel(self.base.bbox),
            visitInfo,
            metadata,
        )

    def assertExpected(self, detMap, checkWavelengths=True):
        """Assert that the ``DistortedDetectorMap``s is as expected

        Parameters
        ----------
        detMap : `pfs.drp.stella.DistortedDetectorMap`
            DetectorMap to check.
        checkWavelengths : `bool`
            Check that wavelengths are correct? If there are no lines, the
            wavelength may be inaccurate, since the straight traces we have in
            the synthetic data don't give any handle on the wavelength fit.
        """
        # Positions as for the original detectorMap
        for fiberId in self.base.getFiberId():
            self.assertFloatsAlmostEqual(detMap.getXCenter(fiberId), self.base.getXCenter(fiberId),
                                         atol=1.5e-2)
            if checkWavelengths:
                self.assertFloatsAlmostEqual(detMap.getWavelength(fiberId), self.base.getWavelength(fiberId),
                                             rtol=5.0e-5)

        # Metadata: we only care that what we planted is there;
        # there may be other stuff that we don't care about.
        self.assertTrue(detMap.getMetadata() is not None)
        self.assertTrue(detMap.metadata is not None)
        self.assertIn("METADATA", detMap.metadata.names())
        self.assertEqual(detMap.metadata.get("METADATA"), self.metadata)
        # VisitInfo: only checking one element, assuming the rest are protected by afw unit tests
        self.assertTrue(detMap.visitInfo is not None)
        self.assertTrue(detMap.getVisitInfo() is not None)
        self.assertEqual(detMap.visitInfo.getDarkTime(), self.darkTime)

    @methodParameters(flatFlux=(10, 200000, 1000, 1000, 1000),
                      numLines=(50, 0, 50, 50, 50),
                      traceTol=(0.05, 0.005, 0.07, 0.07, 0.07),
                      badLine=(False, False, False, True, False),
                      order=(1, 1, 1, 1, 0),
                      )
    def testAdjustment(
        self, flatFlux=1000, numLines=0, arcFlux=10000, traceTol=1.0e-2, badLine=False, order=1
    ):
        """Test adjustment of a detectorMap

        We construct a synthetic image with both trace and lines, and check that
        we can adjust the detectorMap back to what it should be.

        Parameters
        ----------
        flatFlux : `float`
            Flux per row in the trace.
        numLines : `int`
            Number of lines per fiber.
        arcFlux : `float`
            Flux in each line.
        traceTol : `float`
            Tolerance for the trace centroids (pixels).
        badLine : `bool`
            Corrupt the measurements of one line, as for a misidentified line
            with high signal-to-noise? It should be rejected as a bad line.
        order : `int`
            Order of the inaccuracy in the detectorMap, and of the adjustment.
            For order 0, we use the default configuration.
        """
        self.distorted = self.makeDistorted(order)
        rng = np.random.RandomState(12345)
        pfsConfig = makeSyntheticPfsConfig(self.synthConfig, 1234567890, 12345)
        image = makeSyntheticFlat(self.synthConfig, flux=flatFlux, addNoise=True, rng=rng)
        arc = makeSyntheticArc(self.synthConfig, numLines=numLines, flux=arcFlux, fwhm=self.synthConfig.fwhm,
                               addNoise=True, rng=rng)
        image += arc.image
        exposure = lsst.afw.image.makeExposure(lsst.afw.image.makeMaskedImage(image))
        exposure.mask.set(0)

        readnoise = self.synthConfig.readnoise
        gain = self.synthConfig.gain
        exposure.variance.array = readnoise**2/gain + image.array*gain

        refLines = []
        fiberId = self.synthConfig.fiberId[self.synthConfig.numFibers//2]
        for yy in arc.lines:
            refLines.append(ReferenceLine("Fake", self.base.findWavelength(fiberId, yy), arcFlux,
                                          ReferenceLineStatus.GOOD,
                                          "UNKNOWN",
                                          ReferenceLineSource.NONE))
        refLines = ReferenceLineSet.fromRows(refLines)

        profilesConfig = BuildFiberProfilesTask.ConfigClass()
        profilesConfig.pruneMinLength = self.synthConfig.height//2
        profilesConfig.profileRadius = 3
        profilesConfig.doBlindFind = False

        buildFiberProfiles = BuildFiberProfilesTask(config=profilesConfig)
        fiberProfiles = buildFiberProfiles.run(exposure, self.identity, detectorMap=self.base).profiles
        fiberTraces = fiberProfiles.makeFiberTracesFromDetectorMap(self.base)

        centroidLines = CentroidLinesTask()
        centroidTraces = CentroidTracesTask()
        centroidLines.config.fwhm = self.synthConfig.fwhm
        centroidLines.config.doSubtractContinuum = False  # Can bias the measurements if we're off by a lot
        centroidTraces.config.fwhmCol = self.synthConfig.fwhm
        centroidTraces.config.fwhmRow = 0  # Don't smooth rows: the slope is too large
        centroidTraces.config.threshold = 20  # The traceTol values were set using this
        centroidTraces.config.searchRadius = 5  # Our distorted detectorMap can be a bit off
        if numLines > 0:
            lines = centroidLines.run(exposure, refLines, self.distorted, pfsConfig, fiberTraces)
        else:
            lines = ArcLineSet.empty()
        if badLine:
            # Offset one line by several pixels and make it the most precise measurement, so that it
            # would dominate the fit if it weren't rejected.
            badWavelength = np.unique(lines.wavelength)[numLines//2]
            isBad = lines.wavelength == badWavelength
            lines.data.loc[isBad, "y"] += 3.0
            lines.data.loc[isBad, "yErr"] = 0.1*np.nanmin(lines.yErr)
        traces = centroidTraces.run(exposure, self.distorted, pfsConfig)
        for ff in np.unique(traces.fiberId):
            select = traces.fiberId == ff
            rows = traces.y[select]
            centers = traces.x[select]
            expected = self.base.getXCenter(ff, rows.astype(float))
            self.assertLess(robustRms(centers - expected), traceTol)

        logger = logging.getLogger()
        logger.getChild("adjustDetectorMap").setLevel(logging.DEBUG)
        handler = logging.StreamHandler()
        logger.addHandler(handler)

        config = AdjustDetectorMapTask.ConfigClass()
        if order == 0:
            self.assertEqual(config.order, 0)  # Default
            self.assertEqual(config.traceIterations, 1)  # Default
        else:
            config.order = order
        config.badLineMinNum = self.synthConfig.numFibers
        task = AdjustDetectorMapTask(log=logger, config=config)

        if display is not None:
            disp = Display(frame=1, backend=display)
            disp.mtv(exposure)
            self.distorted.display(disp, ctype="red", wavelengths=refLines.wavelength)
            with disp.Buffering():
                for ll in lines:
                    disp.dot("o", ll.x, ll.y, ctype="blue")
                for ff in traces:
                    for tt in traces[ff]:
                        disp.dot("+", tt.peak, tt.row, ctype="blue")

        lines.extend(traces)
        try:
            # Wavelengths are actually for r, but arm=n triggers (single) RotScaleDistortion, for simplicity
            adjusted = task.run(
                self.distorted, lines, "n", self.distorted.visitInfo, self.distorted.metadata
            )
        finally:
            logger.removeHandler(handler)

        if display is not None:
            adjusted.detectorMap.display(disp, ctype="green", wavelengths=refLines.wavelength)

        self.assertExpected(adjusted.detectorMap, checkWavelengths=(numLines > 0))
        assertFitMetadata(self, task, adjusted, lines)
        self.assertGreater(task.metadata["numGoodLines"], 0)
        if badLine:
            isBad = lines.wavelength == badWavelength
            used = (lines.status & ReferenceLineStatus.DETECTORMAP_USED) != 0
            self.assertFalse(np.any(used[isBad]))
            self.assertTrue(np.any(used[~isBad & (lines.description != "Trace")]))

    def testNoLines(self):
        """Without lines, the adjustment fails, but records that there were none"""
        task = AdjustDetectorMapTask()
        with self.assertRaises(FittingError):
            task.run(
                self.distorted, ArcLineSet.empty(), "n", self.distorted.visitInfo, self.distorted.metadata
            )
        self.assertEqual(task.metadata["numGoodLines"], 0)


class FakeLines(SimpleNamespace):
    """Minimal stand-in for an `ArcLineSet`, as used by ``rejectBadLines``"""
    def __len__(self):
        return len(self.wavelength)


class ExclusionZoneTestCase(lsst.utils.tests.TestCase):
    """Test the exclusion zone in the selection of good lines"""

    def makeLines(self, fluxes):
        """Make line measurements of three lines for several fibers

        The first two lines are close together; the third is isolated.

        Parameters
        ----------
        fluxes : `list` of `float`
            Flux of each of the three lines.
        """
        wavelengths = [600.0, 600.1, 650.0]
        numFibers = 5
        fiberId = np.repeat(np.arange(1, numFibers + 1), len(wavelengths)).astype(np.int32)
        wavelength = np.tile(wavelengths, numFibers)
        flux = np.tile(fluxes, numFibers).astype(float)
        num = len(fiberId)
        return ArcLineSet.fromColumns(
            fiberId=fiberId,
            wavelength=wavelength,
            x=np.full(num, 100.0),
            y=np.full(num, 100.0),
            xErr=np.full(num, 0.01),
            yErr=np.full(num, 0.01),
            xx=np.full(num, np.nan),
            yy=np.full(num, np.nan),
            xy=np.full(num, np.nan),
            flux=flux,
            fluxErr=np.full(num, 1.0),
            fluxNorm=np.full(num, np.nan),
            flag=np.zeros(num, dtype=bool),
            status=np.full(num, int(ReferenceLineStatus.GOOD), dtype=np.int32),
            description=["Fake"] * num,
            transition=["UNKNOWN"] * num,
            source=np.full(num, int(ReferenceLineSource.NONE), dtype=np.int32),
        )

    def getGood(self, lines, minRelativeIntensity):
        """Return which wavelengths are good"""
        config = AdjustDetectorMapTask.ConfigClass()
        config.exclusionRadius = 1.0  # pixels
        config.exclusionMinRelativeIntensity = minRelativeIntensity
        task = AdjustDetectorMapTask(config=config)
        good = task.getGoodLines(lines, dispersion=0.2)  # Exclusion radius of 0.2 nm
        return [bool(np.all(good[lines.wavelength == wl])) for wl in (600.0, 600.1, 650.0)]

    def testComparable(self):
        """Lines of comparable flux exclude each other"""
        lines = self.makeLines([1000.0, 500.0, 1000.0])
        self.assertEqual(self.getGood(lines, 0.05), [False, False, True])

    def testFainter(self):
        """A much fainter neighbor doesn't exclude a bright line"""
        lines = self.makeLines([1000.0, 10.0, 1000.0])
        self.assertEqual(self.getGood(lines, 0.05), [True, False, True])
        # Disabled
        self.assertEqual(self.getGood(lines, 0.0), [False, False, True])


class RejectBadLinesTestCase(lsst.utils.tests.TestCase):
    """Test FitDetectorMapTask.rejectBadLines"""
    def setUp(self):
        self.rng = np.random.RandomState(12345)
        self.numWavelengths = 20
        self.numFibers = 50
        self.wavelength = np.repeat(np.linspace(650, 950, self.numWavelengths), self.numFibers)
        self.numLines = self.wavelength.size
        self.yResid = self.rng.normal(0.0, 0.02, self.numLines)
        self.task = AdjustDetectorMapTask()

    def rejectBadLines(self, yResid, isTrace=None, selection=None):
        """Run ``rejectBadLines`` on the residuals

        Parameters
        ----------
        yResid : `np.ndarray` of `float`
            Spectral residuals (pixels).
        isTrace : `np.ndarray` of `bool`, optional
            Which measurements are traces; defaults to none of them.
        selection : `np.ndarray` of `bool`, optional
            Which measurements were used in the fit; defaults to all of them.

        Returns
        -------
        keep : `np.ndarray` of `bool`
            Which measurements to keep.
        """
        if isTrace is None:
            isTrace = np.zeros(self.numLines, dtype=bool)
        if selection is None:
            selection = np.ones(self.numLines, dtype=bool)
        lines = FakeLines(wavelength=self.wavelength)
        stats = Struct(
            xResid=np.zeros(self.numLines),
            yResid=yResid,
            isTrace=isTrace,
            selection=selection,
        )
        return self.task.rejectBadLines(stats, lines)

    def testNoBadLines(self):
        """Nothing is rejected if all lines are good"""
        self.assertTrue(np.all(self.rejectBadLines(self.yResid)))

    def testBadLines(self):
        """Bad lines are rejected, even if they bias the fit"""
        bias = 0.3  # The fit has been dragged by the bad lines
        yResid = self.yResid + bias
        badIndices = [3, 11, 17]
        isBad = np.isin(self.wavelength, np.unique(self.wavelength)[badIndices])
        yResid[isBad] -= 3.0
        keep = self.rejectBadLines(yResid)
        np.testing.assert_array_equal(keep, ~isBad)

    def testThreshold(self):
        """Departures smaller than badLineMinThreshold are not rejected"""
        yResid = self.yResid.copy()
        isSmall = self.wavelength == np.unique(self.wavelength)[5]
        isLarge = self.wavelength == np.unique(self.wavelength)[6]
        yResid[isSmall] += 0.5*self.task.config.badLineMinThreshold
        yResid[isLarge] += 2.0*self.task.config.badLineMinThreshold
        keep = self.rejectBadLines(yResid)
        np.testing.assert_array_equal(keep, ~isLarge)

    def testSparseLines(self):
        """Lines with too few measurements aren't tested, nor are traces"""
        yResid = self.yResid.copy()
        isBad = self.wavelength == np.unique(self.wavelength)[7]
        yResid[isBad] += 3.0
        selection = np.ones(self.numLines, dtype=bool)
        selection[np.flatnonzero(isBad)[self.task.config.badLineMinNum - 1:]] = False
        self.assertTrue(np.all(self.rejectBadLines(yResid, selection=selection)))

        isTrace = isBad.copy()
        self.assertTrue(np.all(self.rejectBadLines(yResid, isTrace=isTrace)))


class AdjustDetectorMapQuartzTestCase(lsst.utils.tests.TestCase):
    """Test the AdjustDetectorMapTask on a quartz lamp image

    There are no wavelength references, so we can't get an absolute wavelength
    solution
    """
    def setUp(self):
        """Construct a ``SplinedDetectorMap`` to play with"""
        self.minWl = 650.0
        self.maxWl = 950.0

        self.synthConfig = SyntheticConfig()
        self.synthConfig.separation = 100  # Avoid having a fiber go down the middle
        self.synthConfig.slope = 0.0

        height = self.synthConfig.height
        dims = self.synthConfig.dims

        traceCenters = self.synthConfig.traceCenters
        numFibers = self.synthConfig.numFibers

        secondOrderMax = 43.21
        flatFlux = 2.0e5
        secondOrder = np.linspace(-secondOrderMax, secondOrderMax, numFibers, True)

        self.image = None
        xCenter = []
        xx = np.linspace(-1, 1, height, True)
        spectrum = np.full(height, flatFlux)
        for ii, (tt, order2) in enumerate(zip(traceCenters, secondOrder)):
            traceOffsets = order2*xx**2
            xCenter.append(tt + traceOffsets)

            fiberImage = makeSpectrumImage(
                spectrum, self.synthConfig.dims, [tt], traceOffsets, self.synthConfig.fwhm
            )

            if self.image is None:
                self.image = fiberImage
            else:
                self.image += fiberImage

        rng = np.random.RandomState(12345)
        addNoiseToImage(self.image, self.synthConfig.gain, self.synthConfig.readnoise, rng)

        self.metadata = 123456
        self.darkTime = 12345.6

        bbox = lsst.geom.Box2I(lsst.geom.Point2I(0, 0), dims)
        fiberId = self.synthConfig.fiberId
        knots = [np.arange(height, dtype=float)]*numFibers
        wavelength = np.linspace(self.minWl, self.maxWl, height, dtype=float)

        self.base = SplinedDetectorMap(bbox, fiberId, knots, xCenter, knots, [wavelength]*numFibers)
        self.identity = CalibIdentity("2020-01-01", 5, "x", 12345)
        self.pfsConfig = makeSyntheticPfsConfig(self.synthConfig, 1234567890, 12345)

        distortionOrder = 1
        numCoeffs = PolynomialDistortion.getNumDistortionForOrder(distortionOrder)
        xDistortion = np.zeros(numCoeffs, dtype=float)
        yDistortion = np.zeros(numCoeffs, dtype=float)

        # Introduce a distortion that we will correct with AdjustDetectorMapTask
        xDistortion[0] = 0.123
        xDistortion[1] = -0.123
        xDistortion[2] = 0.123
        yDistortion[0] = -0.321
        yDistortion[1] = 0.321
        yDistortion[2] = -0.321

        distortion = PolynomialDistortion(
            distortionOrder, Box2D(self.base.bbox), np.concatenate((xDistortion, yDistortion))
        )

        visitInfo = lsst.afw.image.VisitInfo(darkTime=self.darkTime)
        metadata = lsst.daf.base.PropertyList()
        metadata.set("METADATA", self.metadata)

        self.distorted = OpticalModelDetectorMap(
            SlitModel(self.base, [distortion]),
            OpticsModel(self.base),
            DetectorModel(self.base.bbox),
            visitInfo,
            metadata,
        )

    def testAdjustDetectorMap(self):
        exposure = lsst.afw.image.makeExposure(lsst.afw.image.makeMaskedImage(self.image))
        exposure.mask.set(0)

        readnoise = self.synthConfig.readnoise
        gain = self.synthConfig.gain
        exposure.variance.array = readnoise**2/gain + self.image.array*gain

        profilesConfig = BuildFiberProfilesTask.ConfigClass()
        profilesConfig.pruneMinLength = self.synthConfig.height//2
        profilesConfig.profileRadius = 3
        profilesConfig.doBlindFind = False

        centroidTraces = CentroidTracesTask()
        centroidTraces.config.fwhmCol = self.synthConfig.fwhm
        centroidTraces.config.searchRadius = 13  # We've made a fairly large distortion
        lines = ArcLineSet.empty()
        traces = centroidTraces.run(exposure, self.distorted, self.pfsConfig)
        self.assertEqual(np.unique(traces.fiberId).size, self.synthConfig.numFibers)

        logger = logging.getLogger()
        logger.getChild("adjustDetectorMap").setLevel(logging.DEBUG)
        handler = logging.StreamHandler()
        logger.addHandler(handler)

        config = AdjustDetectorMapTask.ConfigClass()
        config.order = 1
        task = AdjustDetectorMapTask(log=logger, config=config)

        if display is not None:
            disp = Display(frame=1, backend=display)
            disp.mtv(exposure)
            self.distorted.display(disp, ctype="red")
            self.base.display(disp, ctype="blue")
            if False:
                with disp.Buffering():
                    for ff in traces:
                        for tt in traces[ff]:
                            disp.dot("+", tt.peak, tt.row, ctype="orange")

        lines.extend(traces)
        try:
            # Wavelengths are actually for r, but arm=n triggers (single) RotScaleDistortion, for simplicity
            adjusted = task.run(self.distorted, lines, "n", self.distorted.visitInfo)
        finally:
            logger.removeHandler(handler)

        if display is not None:
            adjusted.detectorMap.display(disp, ctype="green")

        assertFitMetadata(self, task, adjusted, lines)

        # xCenter
        expected = self.base.getXCenter()
        actual = adjusted.detectorMap.getXCenter()
        diff = actual - expected
        self.assertFloatsAlmostEqual(diff, 0.0, atol=0.2)
        self.assertFloatsAlmostEqual(np.median(diff), 0.0, atol=0.01)
        self.assertLess(robustRms(diff), 0.07)

        # Wavelength
        # Without an absolute wavelength reference, we can't solve for the
        # zeroth-order wavelength distortion.
        if False:
            expected = self.base.getWavelength()
            actual = adjusted.detectorMap.getWavelength()
            diff = actual - expected
            self.assertFloatsAlmostEqual(diff, 0.0, atol=0.02)
            self.assertFloatsAlmostEqual(np.median(diff), 0.0, atol=0.005)
            self.assertLess(robustRms(diff), 0.008)


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    runTests(globals())
