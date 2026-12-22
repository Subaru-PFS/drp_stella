import types

import numpy as np

import lsst.utils.tests
import lsst.afw.detection
import lsst.afw.image
import lsst.geom
from lsst.afw.image import VisitInfo
from lsst.afw.table import SourceCatalog
from lsst.pipe.base import Struct

from pfs.datamodel import FiberStatus
from pfs.drp.stella import ReferenceLine, ReferenceLineSet, ReferenceLineStatus, ReferenceLineSource
from pfs.drp.stella.fitImagePsf import FitImagePsfTask, FitImagePsfConfig, maskNeighboringFibers
from pfs.drp.stella.fitImagePsf import FitImagePsfQaConfig, excludeNearBrighterInvisibleLines
from pfs.drp.stella.fitImagePsf import getNeighborMaskParameters, stackResiduals
from pfs.drp.stella.fitImagePsf import selectEvenlyInRows, selectReserved
from pfs.drp.stella.fitImagePsf import FitImagePsfQaTask, compareCandidateToModel, selectOutliers
from pfs.drp.stella.synthetic import (
    SyntheticConfig,
    makeSyntheticDetectorMap,
    makeSyntheticPfsConfig,
    makeSpectrumImage,
    addNoiseToImage,
)
from pfs.drp.stella.tests.utils import runTests
from pfs.drp.stella.utils.psf import fwhmToSigma

display = None


class FakeReadLineList:
    """Stand-in for `ReadLineListTask`, returning a fixed set of reference lines

    Avoids a dependency on real lamp-header parsing/line-list files, which
    `ReadLineListTask` normally needs: here we simply supply the lines that
    the synthetic arc images were built to contain.
    """

    def __init__(self, lines):
        self.lines = lines
        # FitImagePsfTask.run() reads config.exclusionRadius (to compute a sufficient value); a plain
        # mutable namespace is enough to support that here.
        self.config = types.SimpleNamespace(exclusionRadius=0.0)

    def run(self, detectorMap=None, metadata=None, exclusionRadius=None, arm=None):
        return self.lines


class FakeCandidate:
    """Stand-in for `lsst.meas.algorithms.PsfCandidate`

    Provides only what `maskNeighboringFibers` uses.
    """

    def __init__(self, maskedImage, xCenter, yCenter):
        self.maskedImage = maskedImage
        self.xCenter = xCenter
        self.yCenter = yCenter

    def getMaskedImage(self):
        return self.maskedImage

    def getXCenter(self):
        return self.xCenter

    def getYCenter(self):
        return self.yCenter


def makeLineSpectrum(height, lineRows, fwhm, flux):
    """Make a spectrum of Gaussian lines

    Parameters
    ----------
    height : `int`
        Length of the spectrum (pixels).
    lineRows : `numpy.ndarray` of `float`
        Rows of the lines.
    fwhm : `float`
        Full width at half maximum of the lines (pixels).
    flux : `float`
        Flux of each line.

    Returns
    -------
    spectrum : `numpy.ndarray` of `float`
        Spectrum.
    """
    sigma = fwhmToSigma(fwhm)
    yy = np.arange(height, dtype=np.float64)
    spectrum = np.zeros(height, dtype=np.float32)
    for row in lineRows:
        spectrum += np.exp(-0.5 * ((yy - row) / sigma) ** 2)
    return spectrum * flux / (sigma * np.sqrt(2 * np.pi))


def makeReferenceLines(detMap, lineRows, flux):
    """Make reference lines at the nominated rows of the middle fiber"""
    midFiber = detMap.fiberId[len(detMap.fiberId) // 2]
    return ReferenceLineSet.fromRows(
        [
            ReferenceLine(
                description="Simulated",
                wavelength=detMap.getWavelength(midFiber, row),
                intensity=flux,
                status=ReferenceLineStatus.GOOD,
                transition="UNKNOWN",
                source=ReferenceLineSource.NONE,
            )
            for row in lineRows
        ]
    )


def makeArcExposure(synthConfig, detMap, spectrum, litIndices, visit, rng):
    """Make an arc exposure with a subset of fibers lit

    Parameters
    ----------
    synthConfig : `pfs.drp.stella.synthetic.SyntheticConfig`
        Configuration for synthetic data.
    detMap : `pfs.drp.stella.DetectorMap`
        Synthetic detectorMap, with fibers in the same order as
        ``synthConfig.traceCenters``.
    spectrum : `numpy.ndarray` of `float`
        Spectrum of each lit fiber.
    litIndices : `numpy.ndarray` of `bool`
        Which fibers (in the order of ``detMap.fiberId``) are lit.
    visit : `int`
        Visit identifier.
    rng : `numpy.random.RandomState`
        Random number generator, for the noise and the ``pfsConfig``.

    Returns
    -------
    exposure : `lsst.afw.image.Exposure`
        Arc exposure.
    pfsConfig : `pfs.datamodel.PfsConfig`
        Top-end configuration, with the unlit fibers marked ``BLACKSPOT``.
    """
    image = makeSpectrumImage(
        spectrum,
        synthConfig.dims,
        synthConfig.traceCenters[litIndices],
        synthConfig.traceOffset,
        synthConfig.fwhm,
    )
    addNoiseToImage(image, synthConfig.gain, synthConfig.readnoise, rng)
    exposure = lsst.afw.image.makeExposure(lsst.afw.image.makeMaskedImage(image))
    exposure.mask.set(0)
    exposure.variance.set(synthConfig.readnoise)
    exposure.getInfo().setVisitInfo(VisitInfo(id=visit))

    pfsConfig = makeSyntheticPfsConfig(synthConfig, pfsDesignId=1, visit=visit, rng=rng)
    pfsConfig.fiberStatus[:] = int(FiberStatus.BLACKSPOT)
    pfsConfig.fiberStatus[np.isin(pfsConfig.fiberId, detMap.fiberId[litIndices])] = int(FiberStatus.GOOD)
    return exposure, pfsConfig


class MaskNeighboringFibersTestCase(lsst.utils.tests.TestCase):
    """Tests of `maskNeighboringFibers`"""

    def setUp(self):
        self.fwhm = 3.0
        self.synthConfig = SyntheticConfig()
        self.synthConfig.width = 200
        self.synthConfig.height = 200
        self.synthConfig.separation = 7.0  # Similar to the real fiber pitch
        self.synthConfig.slope = 0.0
        self.synthConfig.fwhm = self.fwhm
        self.detMap = makeSyntheticDetectorMap(self.synthConfig)
        self.lineRow = 100.0
        self.lines = makeReferenceLines(self.detMap, [self.lineRow], 1.0)
        self.stampSize = 17
        self.halfWidth = 3.0
        self.halfHeight = 5.0
        self.threshold = 3.0
        self.targetIndex = len(self.detMap.fiberId) // 2
        self.targetFiberId = int(self.detMap.fiberId[self.targetIndex])

    def makeCandidate(self, neighborAmplitude, targetAmplitude=1000.0):
        """Make a candidate stamp for the target fiber's line

        The target's line has the nominated amplitude. The lines of the
        neighboring fibers (on either side, 7 pixels away: centers are
        outside the region within ``halfWidth`` of the stamp edge) have the
        nominated amplitude, on a noise level of 1.
        """
        xTarget = self.detMap.getXCenter(self.targetFiberId, self.lineRow)
        yTarget = self.detMap.findPoint(self.targetFiberId, self.lines.wavelength[0]).getY()
        half = self.stampSize // 2
        bbox = lsst.geom.Box2I(
            lsst.geom.Point2I(int(round(xTarget)) - half, int(round(yTarget)) - half),
            lsst.geom.Extent2I(self.stampSize, self.stampSize),
        )
        stamp = lsst.afw.image.MaskedImageF(bbox)
        stamp.mask.set(0)
        stamp.variance.set(1.0)
        xx, yy = np.meshgrid(
            np.arange(bbox.getMinX(), bbox.getMaxX() + 1), np.arange(bbox.getMinY(), bbox.getMaxY() + 1)
        )
        sigma = fwhmToSigma(self.fwhm)
        array = np.zeros(xx.shape, dtype=np.float32)
        for offset, amplitude in ((0, targetAmplitude), (-1, neighborAmplitude), (1, neighborAmplitude)):
            fiberId = int(self.detMap.fiberId[self.targetIndex + offset])
            point = self.detMap.findPoint(fiberId, self.lines.wavelength[0])
            array += amplitude * np.exp(
                -0.5 * ((xx - point.getX()) ** 2 + (yy - point.getY()) ** 2) / sigma**2
            )
        stamp.image.array[:] = array
        return FakeCandidate(stamp, xTarget, yTarget)

    def runMasking(self, candidate):
        maskNeighboringFibers(
            [candidate],
            {"fiberId": np.array([self.targetFiberId])},
            self.detMap,
            self.lines,
            self.synthConfig.height,
            self.halfWidth,
            self.halfHeight,
            self.threshold,
        )
        return candidate.getMaskedImage().mask.array & candidate.getMaskedImage().mask.getPlaneBitMask("BAD")

    def testLitNeighbors(self):
        """Lit neighbors near the stamp edge are masked, but not the target"""
        bad = self.runMasking(self.makeCandidate(1000.0))
        half = self.stampSize // 2
        # Columns of the neighbors' lines (7 pixels either side of the target) are masked...
        self.assertTrue(np.all(bad[half, half + 7 :] != 0))
        self.assertTrue(np.all(bad[half, : half - 7 + 1] != 0))
        # ... but not the target's core
        self.assertTrue(np.all(bad[:, half - 2 : half + 3] == 0))
        # ... nor rows beyond halfHeight of the neighbors' lines
        self.assertTrue(np.all(bad[: half - int(self.halfHeight)] == 0))
        self.assertTrue(np.all(bad[half + int(self.halfHeight) + 1 :] == 0))

    def testDarkNeighbors(self):
        """Neighbors without flux are not masked

        The target is bright, so its own wings are significant within the
        neighbors' boxes; they must not be mistaken for the neighbors' flux.
        """
        bad = self.runMasking(self.makeCandidate(0.0, targetAmplitude=1.0e5))
        self.assertTrue(np.all(bad == 0))

    def testLeakingNeighbors(self):
        """Faint flux leaking through dark neighbors is masked"""
        bad = self.runMasking(self.makeCandidate(10.0))  # S/N=10 at the peak, above threshold
        half = self.stampSize // 2
        self.assertTrue(np.all(bad[half, half + 7 :] != 0))
        self.assertTrue(np.all(bad[:, half - 2 : half + 3] == 0))

    def testNoThreshold(self):
        """Without a threshold, neighbors are masked even without flux"""
        self.threshold = None
        self.halfWidth = 2.0
        bad = self.runMasking(self.makeCandidate(0.0, targetAmplitude=1.0e5))
        half = self.stampSize // 2
        # Columns within halfWidth of the neighbors' lines (7 pixels either side of the target) are masked
        self.assertTrue(np.all(bad[half, half + 5 : half + 9] != 0))
        self.assertTrue(np.all(bad[half, half - 8 : half - 4] != 0))
        # ... but not the target's core and inner wings
        self.assertTrue(np.all(bad[:, half - 4 : half + 5] == 0))


class ExcludeNearBrighterInvisibleLinesTestCase(lsst.utils.tests.TestCase):
    """Tests of `excludeNearBrighterInvisibleLines`"""

    def makeLine(self, wavelength, intensity, status=ReferenceLineStatus.GOOD):
        return ReferenceLine(
            description="NeI",
            wavelength=wavelength,
            intensity=intensity,
            status=status,
            transition="UNKNOWN",
            source=ReferenceLineSource.NONE,
        )

    def testExclusion(self):
        notVisible = ReferenceLineStatus.NOT_VISIBLE
        lines = ReferenceLineSet.fromRows(
            [
                self.makeLine(836.80, 5672.0),  # Bright invisible neighbor: excluded
                self.makeLine(837.99, 179000.0, notVisible),
                self.makeLine(850.00, 1000.0),  # Faint invisible neighbor: kept
                self.makeLine(850.50, 50.0, notVisible),
                self.makeLine(860.00, np.nan),  # Unknown intensity, bright invisible neighbor: excluded
                self.makeLine(860.50, 1000.0, notVisible),
                self.makeLine(870.00, 1000.0),  # Bright invisible line beyond the radius: kept
                self.makeLine(871.60, 1.0e5, notVisible),
                self.makeLine(880.00, 1000.0, ReferenceLineStatus.BLEND),  # Already flagged: not counted
                self.makeLine(880.50, 1.0e5, notVisible),
            ]
        )
        numExcluded = excludeNearBrighterInvisibleLines(lines, 1.5)
        self.assertEqual(numExcluded, 2)
        blend = (np.asarray(lines.status) & ReferenceLineStatus.BLEND) != 0
        np.testing.assert_array_equal(
            blend, [True, False, False, False, True, False, False, False, True, False]
        )
        # No exclusion radius means no exclusion
        self.assertEqual(excludeNearBrighterInvisibleLines(lines, 0.0), 0)


class StackResidualsTestCase(lsst.utils.tests.TestCase):
    """Tests of `stackResiduals`"""

    def testStack(self):
        """Pixels unmasked in too few stamps are NaN"""
        numStacked = 100
        stackCount = np.array([[100, 50], [9, 0]], dtype=float)
        stackSum = 0.5 * stackCount
        mean = stackResiduals(stackSum, stackCount, numStacked, 0.1)
        np.testing.assert_array_equal(np.isfinite(mean), [[True, True], [False, False]])
        self.assertFloatsAlmostEqual(mean[np.isfinite(mean)], 0.5, atol=1.0e-12)
        # Without a minimum fraction, only pixels that are never unmasked are NaN
        mean = stackResiduals(stackSum, stackCount, numStacked, 0.0)
        np.testing.assert_array_equal(np.isfinite(mean), [[True, True], [True, False]])


class NeighborMaskParametersTestCase(lsst.utils.tests.TestCase):
    """Tests of `getNeighborMaskParameters`"""

    def testParameters(self):
        for configClass in (FitImagePsfConfig, FitImagePsfQaConfig):
            config = configClass()
            self.assertEqual(
                getNeighborMaskParameters(config, isDense=False), (config.sparseNeighborMaskHalfWidth, None)
            )
            self.assertEqual(
                getNeighborMaskParameters(config, isDense=True),
                (config.neighborMaskHalfWidth, config.neighborPeakThreshold),
            )
            config.doMaskSparseNeighbors = False
            self.assertEqual(
                getNeighborMaskParameters(config, isDense=False),
                (config.neighborMaskHalfWidth, config.neighborPeakThreshold),
            )

    def testConsistent(self):
        """The fit and QA select and mask candidates in the same way"""
        fitConfig = FitImagePsfConfig()
        qaConfig = FitImagePsfQaConfig()
        for name in (
            "neighborMaskHalfWidth",
            "neighborMaskHalfHeight",
            "neighborPeakThreshold",
            "doMaskSparseNeighbors",
            "sparseNeighborMaskHalfWidth",
            "doExcludeNearInvisible",
            "computeExclusionRadius",
        ):
            self.assertEqual(getattr(qaConfig, name), getattr(fitConfig, name), name)


class DenseExposureTestCase(lsst.utils.tests.TestCase):
    """Tests of the handling of dense exposures in `FitImagePsfTask`"""

    def setUp(self):
        self.synthConfig = SyntheticConfig()
        self.synthConfig.width = 600
        self.synthConfig.height = 1000
        self.synthConfig.separation = 10.0  # Less than the stamp size: dense if all fibers are lit
        self.synthConfig.slope = 0.0
        self.synthConfig.fwhm = 3.21
        self.detMap = makeSyntheticDetectorMap(self.synthConfig)

    def makeTask(self):
        config = FitImagePsfConfig()
        config.centroidLines.fwhm = self.synthConfig.fwhm
        config.centroidLines.doSubtractContinuum = False
        config.centroidLines.doSubtractTraces = False
        return FitImagePsfTask(config=config)

    def testSeparation(self):
        """Test measureLitFiberSeparation"""
        task = self.makeTask()
        rng = np.random.RandomState(12345)
        pfsConfig = makeSyntheticPfsConfig(self.synthConfig, pfsDesignId=1, visit=1, rng=rng)
        fiberId = self.detMap.fiberId
        separation = self.synthConfig.separation

        pfsConfig.fiberStatus[:] = int(FiberStatus.GOOD)
        self.assertFloatsAlmostEqual(task.measureLitFiberSeparation(pfsConfig, self.detMap), separation)
        self.assertFloatsAlmostEqual(task.measureLitFiberSeparation(None, self.detMap), separation)

        pfsConfig.fiberStatus[:] = int(FiberStatus.BLACKSPOT)
        pfsConfig.fiberStatus[np.isin(pfsConfig.fiberId, fiberId[::4])] = int(FiberStatus.GOOD)
        self.assertFloatsAlmostEqual(task.measureLitFiberSeparation(pfsConfig, self.detMap), 4 * separation)

        pfsConfig.fiberStatus[:] = int(FiberStatus.BLACKSPOT)
        pfsConfig.fiberStatus[pfsConfig.fiberId == fiberId[len(fiberId) // 2]] = int(FiberStatus.GOOD)
        self.assertEqual(task.measureLitFiberSeparation(pfsConfig, self.detMap), np.inf)

    def makeGroup(self, task, ids, isDense):
        """Make a group of candidates

        The candidates are stand-ins: just their IDs, which are also the IDs
        of the catalog records, so we can check that they remain aligned.
        """
        catalog = SourceCatalog(task.centroidLines.schema)
        for ii in ids:
            catalog.addNew().setId(int(ii))
        return Struct(candidates=list(ids), catalog=catalog, isDense=isDense)

    def testLimitDenseCandidates(self):
        """Test limitDenseCandidates"""
        task = self.makeTask()
        task.config.denseCandidateRatio = 0.5

        def makeGroups():
            return [
                self.makeGroup(task, range(0, 100), False),
                self.makeGroup(task, range(1000, 1300), True),
                self.makeGroup(task, range(2000, 2100), True),
            ]

        groups = makeGroups()
        task.limitDenseCandidates(groups, seed=1)
        self.assertEqual(groups[0].candidates, list(range(0, 100)))  # Sparse is unchanged
        self.assertEqual(len(groups[1].candidates) + len(groups[2].candidates), 50)
        for group in groups:
            self.assertEqual(group.candidates, [int(ii) for ii in group.catalog["id"]])
        for group, (start, stop) in zip(groups[1:], ((1000, 1300), (2000, 2100))):
            self.assertTrue(all(start <= ii < stop for ii in group.candidates))

        # No limit
        task.config.denseCandidateRatio = None
        groups = makeGroups()
        task.limitDenseCandidates(groups, seed=1)
        self.assertEqual([len(group.candidates) for group in groups], [100, 300, 100])

        # Only dense, or only sparse
        task.config.denseCandidateRatio = 0.5
        for isDense in (True, False):
            groups = [
                self.makeGroup(task, range(0, 100), isDense),
                self.makeGroup(task, range(200, 400), isDense),
            ]
            task.limitDenseCandidates(groups, seed=1)
            self.assertEqual([len(group.candidates) for group in groups], [100, 200])

    def testRun(self):
        """Fit a PSF from a sparse and a dense exposure

        The sparse exposure has every 4th fiber lit, and the dense exposure
        has all fibers lit (with neighboring fibers' lines in each stamp). The
        dense candidates should be limited relative to the sparse candidates,
        the neighbors' lines should be masked in the dense stamps, and the
        PSF should match the (Gaussian) truth.
        """
        rng = np.random.RandomState(12345)
        flux = 5.0e5
        lineRows = np.linspace(0, self.synthConfig.height - 1, 12)[1:-1]
        spectrum = makeLineSpectrum(self.synthConfig.height, lineRows, self.synthConfig.fwhm, flux)

        task = self.makeTask()
        task.readLineList = FakeReadLineList(makeReferenceLines(self.detMap, lineRows, flux))

        numFibers = len(self.detMap.fiberId)
        sparseIndices = np.zeros(numFibers, dtype=bool)
        sparseIndices[::4] = True
        denseIndices = np.ones(numFibers, dtype=bool)
        sparseExposure, sparsePfsConfig = makeArcExposure(
            self.synthConfig, self.detMap, spectrum, sparseIndices, 1000, rng
        )
        denseExposure, densePfsConfig = makeArcExposure(
            self.synthConfig, self.detMap, spectrum, denseIndices, 1001, rng
        )

        result = task.run(
            [sparseExposure, denseExposure], [sparsePfsConfig, densePfsConfig], self.detMap, arm="r"
        )

        # Identify the exposure each candidate came from by its pixels
        fromDense = []
        for cand in result.allCandidates:
            stamp = cand.getMaskedImage()
            bbox = stamp.getBBox()
            isDense = np.array_equal(stamp.image.array, denseExposure.image[bbox].array)
            isSparse = np.array_equal(stamp.image.array, sparseExposure.image[bbox].array)
            self.assertNotEqual(isDense, isSparse)
            fromDense.append(isDense)
        fromDense = np.array(fromDense)
        numDense = np.sum(fromDense)
        numSparse = np.sum(~fromDense)
        self.assertGreater(numSparse, 0)
        self.assertGreater(numDense, 0)
        self.assertLessEqual(numDense, task.config.denseCandidateRatio * numSparse)
        # Candidates from the dense exposure have their neighbors masked
        badBit = denseExposure.mask.getPlaneBitMask("BAD")
        masked = np.array(
            [np.any(cand.getMaskedImage().mask.array & badBit) for cand in result.allCandidates]
        )
        self.assertTrue(np.all(masked[fromDense]))

        sigma = fwhmToSigma(self.synthConfig.fwhm)
        shape = result.psf.computeShape(result.psf.getAveragePosition())
        self.assertFloatsAlmostEqual(shape.getIxx(), sigma**2, rtol=0.2)
        self.assertFloatsAlmostEqual(shape.getIyy(), sigma**2, rtol=0.2)

        self.checkCandidateTable(result, [sparseExposure, denseExposure])

    def checkCandidateTable(self, result, exposures):
        """Check the table of candidates, and matching it in the QA task

        Parameters
        ----------
        result : `lsst.pipe.base.Struct`
            Result of `FitImagePsfTask.run`.
        exposures : `list` of `lsst.afw.image.ExposureF`
            Exposures that were fit.
        """
        table = result.candidates
        self.assertEqual(len(table), len(result.allCandidates))
        self.assertEqual(len(table), len(result.usedCatalog))
        self.assertFloatsEqual(table["fiberId"], result.usedCatalog["fiberId"])
        self.assertEqual(set(table["visit"]), {exp.visitInfo.id for exp in exposures})
        # Reserved candidates aren't sent to the determiner; used candidates were sent
        self.assertFalse(np.any(table["reserved"] & table["selected"]))
        self.assertTrue(np.all(table["selected"][table["used"]]))
        self.assertTrue(np.array_equal(table["outlier"], table["selected"] & ~table["used"]))
        self.assertGreater(table["used"].sum(), 0)

        qa = FitImagePsfQaTask()
        for visit in set(table["visit"]):
            select = (table["visit"] == visit).values
            catalog = result.usedCatalog[select].copy(deep=True)
            status = qa.matchFitCandidates(catalog, visit, table)
            self.assertTrue(np.array_equal(status.used, table["used"].values[select]))
            self.assertTrue(np.array_equal(status.reserved, table["reserved"].values[select]))


class FitImagePsfTestCase(lsst.utils.tests.TestCase):
    def testMultipleExposures(self):
        """Fit a PSF from a series of exposures, each with a different 1-in-4
        subset of fibers lit, and check that the combined candidate list spans
        all fibers and that the recovered PSF matches the (Gaussian) truth.
        """
        rng = np.random.RandomState(12345)
        fwhm = 3.21
        flux = 5.0e5
        numVisits = 4
        numLines = 15

        synthConfig = SyntheticConfig()
        synthConfig.width = 1200
        synthConfig.separation = 40.0
        synthConfig.slope = 0.0  # keep traces straight, so edge fibers don't wander into the PSF-stamp margin
        synthConfig.fwhm = fwhm

        detMap = makeSyntheticDetectorMap(synthConfig)
        fiberId = detMap.fiberId  # same order as synthConfig.traceCenters

        # Build the (shared) spectrum: a fixed set of lines, same for every fiber/visit
        lineRows = np.linspace(0, synthConfig.height - 1, numLines + 2)[1:-1]
        sigma = fwhmToSigma(fwhm)
        yy = np.arange(synthConfig.height, dtype=np.float64)
        norm = 1.0 / (sigma * np.sqrt(2 * np.pi))
        spectrum = np.zeros(synthConfig.height, dtype=np.float32)
        for row in lineRows:
            spectrum += np.exp(-0.5 * ((yy - row) / sigma) ** 2)
        spectrum *= flux * norm

        midFiber = fiberId[len(fiberId) // 2]
        referenceLines = ReferenceLineSet.fromRows(
            [
                ReferenceLine(
                    description="Simulated",
                    wavelength=detMap.getWavelength(midFiber, row),
                    intensity=flux,
                    status=ReferenceLineStatus.GOOD,
                    transition="UNKNOWN",
                    source=ReferenceLineSource.NONE,
                )
                for row in lineRows
            ]
        )

        config = FitImagePsfConfig()
        config.centroidLines.fwhm = fwhm
        config.centroidLines.doSubtractContinuum = False
        config.centroidLines.doSubtractTraces = False
        config.reserve.fraction = 0.2
        task = FitImagePsfTask(config=config)
        task.readLineList = FakeReadLineList(referenceLines)

        exposures = []
        pfsConfigs = []
        litFiberSets = []
        for visit in range(numVisits):
            litFiberId = fiberId[visit::numVisits]
            litFiberSets.append(set(litFiberId.tolist()))
            indices = np.isin(fiberId, litFiberId)

            image = makeSpectrumImage(
                spectrum,
                synthConfig.dims,
                synthConfig.traceCenters[indices],
                synthConfig.traceOffset,
                synthConfig.fwhm,
            )
            addNoiseToImage(image, synthConfig.gain, synthConfig.readnoise, rng)

            exposure = lsst.afw.image.makeExposure(lsst.afw.image.makeMaskedImage(image))
            exposure.mask.set(0)
            exposure.variance.set(synthConfig.readnoise)
            exposure.getInfo().setVisitInfo(VisitInfo(id=1000 + visit))

            pfsConfig = makeSyntheticPfsConfig(synthConfig, pfsDesignId=1, visit=1000 + visit, rng=rng)
            pfsConfig.fiberStatus[:] = int(FiberStatus.BLACKSPOT)
            pfsConfig.fiberStatus[np.isin(pfsConfig.fiberId, litFiberId)] = int(FiberStatus.GOOD)

            exposures.append(exposure)
            pfsConfigs.append(pfsConfig)

        result = task.run(exposures, pfsConfigs, detMap, arm="r", spectrograph=1)

        # All fibers (from all 4 visits) should have contributed candidates
        seenFiberId = set(int(ff) for ff in result.usedCatalog["fiberId"])
        self.assertEqual(seenFiberId, set.union(*litFiberSets))
        self.assertEqual(seenFiberId, set(int(ff) for ff in fiberId))

        # Some sources should have been reserved for validation, and excluded from the determiner
        numUsed = len(result.usedCatalog)
        self.assertGreater(numUsed, 0)
        numReserved = int(np.sum(result.usedCatalog["calib_psf_reserved"]))
        self.assertGreater(numReserved, 0)
        self.assertLess(numReserved, numUsed)

        # Recovered PSF shape should match the (Gaussian) ground truth
        shape = result.psf.computeShape(result.psf.getAveragePosition())
        self.assertFloatsAlmostEqual(shape.getIxx(), sigma**2, rtol=0.2)
        self.assertFloatsAlmostEqual(shape.getIyy(), sigma**2, rtol=0.2)


class SelectReservedTestCase(lsst.utils.tests.TestCase):
    def makeCatalog(self, fiberId, wavelength):
        schema = SourceCatalog.Table.makeMinimalSchema()
        schema.addField("fiberId", type=np.int32, doc="Fiber identifier")
        schema.addField("wavelength", type=float, doc="Line wavelength")
        catalog = SourceCatalog(schema)
        for ff, wl in zip(fiberId, wavelength):
            record = catalog.addNew()
            record["fiberId"] = ff
            record["wavelength"] = wl
        return catalog

    def testSelectReserved(self):
        """The selection depends on the line, not on its place in the catalog"""
        rng = np.random.RandomState(12345)
        num = 2000
        fiberId = rng.randint(1, 650, size=num)
        wavelength = rng.uniform(600.0, 950.0, size=num)
        fraction = 0.2
        reserved = selectReserved(self.makeCatalog(fiberId, wavelength), 123, fraction)
        self.assertFloatsAlmostEqual(reserved.mean(), fraction, atol=0.03)

        # A subset, in a different order
        indices = rng.permutation(num)[: num // 2]
        subset = selectReserved(self.makeCatalog(fiberId[indices], wavelength[indices]), 123, fraction)
        np.testing.assert_array_equal(subset, reserved[indices])

        # A different visit gives a different selection
        other = selectReserved(self.makeCatalog(fiberId, wavelength), 456, fraction)
        self.assertFalse(np.all(other == reserved))

        # No reservation
        self.assertFalse(np.any(selectReserved(self.makeCatalog(fiberId, wavelength), 123, 0.0)))


class SelectEvenlyInRowsTestCase(lsst.utils.tests.TestCase):
    """Tests of selectEvenlyInRows"""

    def testFewer(self):
        """All selected if there are no more than the maximum"""
        rows = np.linspace(0.0, 4000.0, 50)
        self.assertTrue(np.all(selectEvenlyInRows(rows, 50, 10)))

    def testEven(self):
        """Crowded rows don't dominate the selection"""
        rng = np.random.default_rng(12345)
        crowded = rng.uniform(3000.0, 3100.0, size=2000)  # bin 7
        sparse = rng.uniform(0.0, 300.0, size=30)  # bin 0
        medium = rng.uniform(1700.0, 1900.0, size=500)  # bin 4
        rows = np.concatenate([crowded, sparse, medium, [4000.0]])
        select = selectEvenlyInRows(rows, 1000, 10, seed=1)
        self.assertEqual(select.sum(), 1000)
        # The sparse bins keep everything
        self.assertTrue(np.all(select[2000:2030]))
        self.assertTrue(select[-1])
        # The rest is shared equally between the other two
        numCrowded = select[:2000].sum()
        numMedium = select[2030:2530].sum()
        self.assertLessEqual(abs(int(numCrowded) - int(numMedium)), 1)
        self.assertEqual(numCrowded + numMedium, 1000 - 31)

        # Reproducible
        np.testing.assert_array_equal(select, selectEvenlyInRows(rows, 1000, 10, seed=1))

    def testRemainder(self):
        """A quota that doesn't divide evenly is still filled exactly"""
        rows = np.repeat(np.arange(7) * 100.0, 10)
        for maxNumber in (1, 5, 13, 69):
            with self.subTest(maxNumber=maxNumber):
                select = selectEvenlyInRows(rows, maxNumber, 7)
                self.assertEqual(select.sum(), maxNumber)
                counts = np.bincount((rows[select] // 100).astype(int), minlength=7)
                self.assertLessEqual(counts.max() - counts.min(), 1)


class SelectOutliersTestCase(lsst.utils.tests.TestCase):
    """Tests of selectOutliers"""

    def testSelect(self):
        """Candidates far above the median are selected; NaNs never are"""
        rng = np.random.default_rng(12345)
        chi2 = rng.uniform(5.0, 15.0, size=100)
        chi2[[3, 50, 70]] = [500.0, 800.0, 1000.0]
        chi2[10] = np.nan
        result = selectOutliers(chi2, 10.0, 0.2)
        self.assertEqual(set(np.flatnonzero(result.select)), {3, 50, 70})
        self.assertFloatsAlmostEqual(result.median, np.nanmedian(chi2))
        self.assertFloatsAlmostEqual(result.threshold, 10.0 * result.median)

    def testMaxFraction(self):
        """No more than the maximum fraction (the worst) are selected"""
        chi2 = np.ones(20)
        chi2[:6] = [100.0, 600.0, 200.0, 500.0, 300.0, 400.0]
        result = selectOutliers(chi2, 10.0, 0.1)  # at most 2
        self.assertEqual(set(np.flatnonzero(result.select)), {1, 3})

    def testNone(self):
        """Nothing is selected when there are no outliers, or no finite values"""
        self.assertFalse(np.any(selectOutliers(np.linspace(1.0, 5.0, 50), 10.0, 0.2).select))
        result = selectOutliers(np.full(5, np.nan), 10.0, 0.2)
        self.assertFalse(np.any(result.select))
        self.assertTrue(np.isnan(result.threshold))


class CompareCandidateToModelTestCase(lsst.utils.tests.TestCase):
    """Tests of compareCandidateToModel"""

    def setUp(self):
        self.sigma = 1.3
        self.size = 19
        self.psf = lsst.afw.detection.GaussianPsf(self.size, self.size, self.sigma)
        self.center = lsst.geom.Point2D(100.0, 200.0)
        self.variance = 4.0

    def makeCandidate(self, sigma, flux, rng, offset=(0.0, 0.0)):
        """Make a candidate with a Gaussian of the given width and flux

        The Gaussian is offset from the candidate's position by ``offset``.
        """
        half = self.size // 2
        bbox = lsst.geom.Box2I(
            lsst.geom.Point2I(int(self.center.getX()) - half, int(self.center.getY()) - half),
            lsst.geom.Extent2I(self.size, self.size),
        )
        image = lsst.afw.image.MaskedImageF(bbox)
        xx, yy = np.meshgrid(
            np.arange(bbox.getMinX(), bbox.getMaxX() + 1) - self.center.getX() - offset[0],
            np.arange(bbox.getMinY(), bbox.getMaxY() + 1) - self.center.getY() - offset[1],
        )
        model = flux * np.exp(-0.5 * (xx**2 + yy**2) / sigma**2) / (2 * np.pi * sigma**2)
        image.image.array[:] = model + rng.normal(0.0, np.sqrt(self.variance), size=model.shape)
        image.variance.array[:] = self.variance
        return FakeCandidate(image, self.center.getX(), self.center.getY())

    def testGood(self):
        """A candidate that matches the model has reduced chi^2 ~ 1"""
        rng = np.random.default_rng(12345)
        candidate = self.makeCandidate(self.sigma, 1.0e4, rng)
        result = compareCandidateToModel(self.psf, candidate, 0)
        self.assertIsNotNone(result)
        self.assertEqual(result.numGood, self.size**2)
        self.assertLess(abs(result.reducedChi2 - 1.0), 0.3)
        self.assertEqual(result.chi.shape, (self.size, self.size))

    def testOffCenter(self):
        """The model center is fit, so an offset candidate isn't an outlier

        The candidate's position (from the line peak) may differ from the
        center of the PSF model (e.g., piff's is the centroid).
        """
        rng = np.random.default_rng(12345)
        offset = (0.3, -0.2)
        candidate = self.makeCandidate(self.sigma, 1.0e4, rng, offset)
        fixed = compareCandidateToModel(self.psf, candidate, 0, numCenterIterations=0)
        self.assertGreater(fixed.reducedChi2, 10.0)
        self.assertEqual(fixed.xShift, 0.0)
        result = compareCandidateToModel(self.psf, candidate, 0)
        self.assertLess(abs(result.reducedChi2 - 1.0), 0.3)
        self.assertFloatsAlmostEqual(result.xShift, offset[0], atol=0.01)
        self.assertFloatsAlmostEqual(result.yShift, offset[1], atol=0.01)

    def testBad(self):
        """A bright candidate that's broader than the model has large chi^2"""
        rng = np.random.default_rng(12345)
        candidate = self.makeCandidate(2.0 * self.sigma, 1.0e5, rng)
        self.assertGreater(compareCandidateToModel(self.psf, candidate, 0).reducedChi2, 100.0)

    def testMask(self):
        """Masked pixels are excluded; too few good pixels gives None"""
        rng = np.random.default_rng(12345)
        candidate = self.makeCandidate(2.0 * self.sigma, 1.0e5, rng)
        mask = candidate.getMaskedImage().mask
        bad = mask.getPlaneBitMask("BAD")
        mask.array[:] = bad
        self.assertIsNone(compareCandidateToModel(self.psf, candidate, bad))
        mask.array[:] = 0
        mask.array[:, 6:13] = bad  # Mask the broad core: the rest is nearly empty, so chi^2 is reduced
        masked = compareCandidateToModel(self.psf, candidate, bad)
        self.assertEqual(masked.numGood, self.size * (self.size - 7))
        self.assertTrue(np.all(np.isnan(masked.chi[:, 6:13])))


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    runTests(globals())
