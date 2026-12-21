import types

import numpy as np

import lsst.utils.tests

from lsst.afw.detection import GaussianPsf
from lsst.afw.image import ImageD, ImageF, MaskedImageF, makeExposure
from lsst.afw.math import FixedKernel
from lsst.geom import Point2D
from lsst.meas.algorithms import ImagePsf, KernelPsf

from pfs.drp.stella.centroidBias import (
    getPsfCandidateRowRange,
    measurePsfCoreNegativity,
    TracePeakCorrection,
    calculatePeakToCentroidBias,
    calculatePsfPeakOffsets,
    makeFiberRowGrid,
)
from pfs.drp.stella.centroidLines import CentroidLinesConfig
from pfs.drp.stella.centroidTraces import CentroidTracesTask
from pfs.drp.stella.convolvedPsf import ConvolvedPsf
from pfs.drp.stella.synthetic import SyntheticConfig, makeSyntheticDetectorMap
from pfs.drp.stella.tests import runTests
from pfs.drp.stella.utils.psf import makeGaussianPsf


class PsfBiasTestCase(lsst.utils.tests.TestCase):
    """Tests of `pfs.drp.stella.centroidBias.calculatePeakToCentroidBias`"""

    def testNoKernel(self):
        """For a symmetric Gaussian PSF, peak and centroid should agree almost exactly"""
        psf = GaussianPsf(25, 25, 2.0)

        # At exact integer positions, a symmetric PSF's peak and centroid coincide exactly
        # (up to floating-point round-off): a basic correctness check with a known answer.
        x = np.array([100.0, 200.0, 300.0])
        y = np.array([150.0, 250.0, 50.0])
        xBias, yBias = calculatePeakToCentroidBias(psf, x, y)
        self.assertFloatsAlmostEqual(xBias, 0.0, atol=1.0e-6)
        self.assertFloatsAlmostEqual(yBias, 0.0, atol=1.0e-6)

        # At generic sub-pixel positions, the sub-pixel resampling used to realize the PSF
        # introduces a tiny amount of real (if practically negligible) asymmetry, but it should
        # still be far smaller than the deliberately-asymmetric-kernel case in testKernel below.
        x = np.array([100.3, 200.7, 300.5])
        y = np.array([150.2, 250.6, 50.1])
        xBias, yBias = calculatePeakToCentroidBias(psf, x, y)
        self.assertTrue(np.all(np.abs(xBias) < 0.02))
        self.assertTrue(np.all(np.abs(yBias) < 0.02))

    def makeAsymmetricKernel(
        self,
        halfWidth: int,
        mainSigma: float = 0.8,
        wingSigma: float = 2.5,
        wingAmplitude: float = 0.2,
        wingOffset: float = 3.0,
    ) -> np.ndarray:
        """Make a deliberately asymmetric kernel: a narrow core plus a fainter, offset, broader wing

        The core dominates the peak location; the faint wing shifts the kernel's first moment
        without much moving the peak -- the same qualitative effect a real, non-Gaussian PSF's
        asymmetric wings have on `SdssCentroidAlgorithm` (see the module docstring).
        """
        offset = np.arange(-halfWidth, halfWidth + 1)
        xx, yy = np.meshgrid(offset, offset)
        core = np.exp(-0.5 * (xx**2 + yy**2) / mainSigma**2)
        wing = wingAmplitude * np.exp(-0.5 * ((xx - wingOffset) ** 2 + yy**2) / wingSigma**2)
        kernel = core + wing
        kernel /= kernel.sum()
        return kernel

    def makeKernel(self, array: np.ndarray) -> FixedKernel:
        """Make an `lsst.afw.math.Kernel` from an array"""
        image = ImageD(array.shape[1], array.shape[0])
        image.array[:] = array
        return FixedKernel(image)

    def testKernel(self):
        """Applying a deliberately asymmetric kernel shifts the measured bias"""
        halfWidth = 6
        array = self.makeAsymmetricKernel(halfWidth)
        offset = np.arange(-halfWidth, halfWidth + 1)
        firstMoment = np.sum(array.sum(axis=0) * offset) / array.sum()
        self.assertGreater(abs(firstMoment), 0.1)  # genuinely, usefully asymmetric

        psf = GaussianPsf(25, 25, 1.5)
        x = np.array([100.0])
        y = np.array([100.0])
        xBiasBare, _ = calculatePeakToCentroidBias(psf, x, y)
        xBiasKernel, _ = calculatePeakToCentroidBias(psf, x, y, kernel=self.makeKernel(array))

        # The kernel is applied as a correlation (the afw convention), so it shifts the full centroid
        # by (very close to) minus its first moment, but the peak-based estimate lags behind (shifts by
        # less) -- so the *bias* (peak - centroid) shifts substantially in the same direction as the
        # kernel's own asymmetry, by less than the full first moment.
        shift = xBiasKernel[0] - xBiasBare[0]
        self.assertGreater(shift * np.sign(firstMoment), 0.05)
        self.assertLess(abs(shift), abs(firstMoment))

    def testLargeShift(self):
        """A kernel that shifts the PSF by more than the peak search radius

        The bias should be the same as without the shift.
        """
        halfWidth = 8
        shift = 6  # Larger than peakSearch
        array = self.makeAsymmetricKernel(halfWidth)
        shifted = np.zeros((2 * halfWidth + 1 + 2 * shift, 2 * halfWidth + 1))
        shifted[2 * shift :, :] = (
            array  # Kernel center is now offset by +shift in y: shifts the PSF by -shift
        )

        psf = GaussianPsf(25, 25, 1.5)
        x = np.array([100.0, 200.3])
        y = np.array([100.0, 150.6])
        xBias, yBias = calculatePeakToCentroidBias(psf, x, y, kernel=self.makeKernel(array), peakSearch=3)
        xBiasShifted, yBiasShifted = calculatePeakToCentroidBias(
            psf, x, y, kernel=self.makeKernel(shifted), peakSearch=3
        )
        self.assertFloatsAlmostEqual(xBiasShifted, xBias, atol=1.0e-3)
        self.assertFloatsAlmostEqual(yBiasShifted, yBias, atol=1.0e-3)

    def testBadCentroid(self):
        """A kernel that sums to (nearly) zero gives NaN, rather than crashing"""
        psf = GaussianPsf(25, 25, 1.5)
        x = np.array([100.0, 200.3])
        y = np.array([100.0, 150.6])
        for value in (-1.0, -0.999):
            array = np.zeros((5, 5))
            array[2, 2] = 1.0
            array[2, 3] = value
            xBias, yBias = calculatePeakToCentroidBias(psf, x, y, kernel=self.makeKernel(array))
            self.assertTrue(np.all(np.isnan(xBias)))
            self.assertTrue(np.all(np.isnan(yBias)))

    def testOffImage(self):
        """A position whose PSF doesn't overlap the working image gives NaN"""
        psf = GaussianPsf(25, 25, 1.5)
        x = np.array([-100.0, 100.0])
        y = np.array([100.0, 100.0])
        xBias, yBias = calculatePeakToCentroidBias(psf, x, y)
        self.assertTrue(np.isnan(xBias[0]))
        self.assertTrue(np.isnan(yBias[0]))
        self.assertTrue(np.isfinite(xBias[1]))
        self.assertTrue(np.isfinite(yBias[1]))

    def testCentroidFailure(self):
        """A failed centroid gives NaN, rather than the peak pixel

        A kernel with two well-separated spikes makes a double-peaked image
        with a minimum at the centroid, so SdssCentroid fails and falls back
        to the peak pixel.
        """
        psf = GaussianPsf(25, 25, 1.5)
        x = np.array([100.0])
        y = np.array([100.0])
        separation = 3
        array = np.zeros((2 * separation + 1, 2 * separation + 1))
        array[separation, 0] = 1.0
        array[separation, -1] = 1.0
        xBias, yBias = calculatePeakToCentroidBias(psf, x, y, kernel=self.makeKernel(array))
        self.assertTrue(np.all(np.isnan(xBias)))
        self.assertTrue(np.all(np.isnan(yBias)))

    def testErrors(self):
        """Invalid kernels raise, rather than returning a bogus bias"""
        psf = GaussianPsf(25, 25, 1.5)
        x = np.array([100.0])
        y = np.array([100.0])
        array = self.makeAsymmetricKernel(6)
        with self.assertRaises(TypeError):
            calculatePeakToCentroidBias(psf, x, y, kernel=array)  # Not an lsst.afw.math.Kernel
        with self.assertRaises(ValueError):
            calculatePeakToCentroidBias(psf, x, y, kernel=self.makeKernel(array[:-1, :-1]))  # Even size


def makeSkewedPsf(
    halfWidth: int = 10,
    sigma: float = 1.2,
    wingAmplitude: float = 0.15,
    wingSigma: float = 1.5,
    wingX: float = 2.5,
    wingY: float = 3.0,
) -> KernelPsf:
    """Make a PSF whose asymmetry in x differs between rows

    The wing is offset in both x and y, so it barely affects the peak of the
    2D image (as measured for lines), but it is added to the core when the PSF
    is collapsed in y (as for traces).
    """
    offset = np.arange(-halfWidth, halfWidth + 1)
    xx, yy = np.meshgrid(offset, offset)
    array = np.exp(-0.5 * (xx**2 + yy**2) / sigma**2)
    array += wingAmplitude * np.exp(-0.5 * ((xx - wingX) ** 2 + (yy - wingY) ** 2) / wingSigma**2)
    array /= array.sum()
    image = ImageD(array.shape[1], array.shape[0])
    image.array[:] = array
    return KernelPsf(FixedKernel(image))


class PsfPeakOffsetsTestCase(lsst.utils.tests.TestCase):
    """Tests of `pfs.drp.stella.centroidBias.calculatePsfPeakOffsets`"""

    def testGaussian(self):
        """For a symmetric Gaussian PSF, there are no offsets"""
        psf = GaussianPsf(25, 25, 1.3)
        x = np.array([100.0, 200.0, 300.0])
        y = np.array([150.0, 250.0, 50.0])
        offsets = calculatePsfPeakOffsets(psf, x, y)
        for name in ("xLineBias", "yLineBias", "xTraceBias", "traceToLineX"):
            self.assertFloatsAlmostEqual(getattr(offsets, name), 0.0, atol=1.0e-6, msg=name)
        self.assertFloatsAlmostEqual(offsets.xCentroid, x, atol=1.0e-6)
        self.assertFloatsAlmostEqual(offsets.yCentroid, y, atol=1.0e-6)

        # The line bias is the same as from calculatePeakToCentroidBias
        x = np.array([100.3, 200.7])
        y = np.array([150.2, 250.6])
        offsets = calculatePsfPeakOffsets(psf, x, y)
        xBias, yBias = calculatePeakToCentroidBias(psf, x, y)
        self.assertFloatsEqual(offsets.xLineBias, xBias)
        self.assertFloatsEqual(offsets.yLineBias, yBias)
        self.assertTrue(np.all(np.abs(offsets.traceToLineX) < 0.02))

    def testMatchesCentroidTraces(self):
        """The predicted trace peak matches CentroidTracesTask on a continuum

        We render a continuum from a skewed PSF (by adding the PSF at
        finely-spaced positions along the trace), and measure it with
        `CentroidTracesTask`.
        """
        psf = makeSkewedPsf()
        config = SyntheticConfig()
        config.width = 180
        config.height = 100
        config.separation = 60
        config.slope = 0.0
        detMap = makeSyntheticDetectorMap(config)
        self.assertEqual(len(detMap), 1)
        fiberId = int(detMap.fiberId[0])

        flux = 1.0e4
        step = 0.25
        image = ImageF(config.width, config.height)
        bbox = image.getBBox()
        for yy in np.arange(-20, config.height + 20, step):
            stamp = psf.computeImage(Point2D(detMap.getXCenter(fiberId, float(yy)), yy))
            overlap = stamp.getBBox()
            overlap.clip(bbox)
            if not overlap.isEmpty():
                image[overlap].array += step * flux * stamp[overlap].array
        maskedImage = MaskedImageF(image)
        maskedImage.variance.array[:] = np.maximum(image.array, 1.0)
        task = CentroidTracesTask()
        # The correction is on by default, so the PSF is required
        with self.assertRaises(RuntimeError):
            task.run(makeExposure(maskedImage), detMap)
        task.config.doCorrectPsf = False
        lines = task.run(makeExposure(maskedImage), detMap)
        self.assertGreater(len(lines), 50)
        self.assertFalse(task.metadata["psfCorrected"])
        measured = np.median(lines.x)

        xx = detMap.getXCenter(fiberId, 50.0)
        offsets = calculatePsfPeakOffsets(psf, np.array([xx]), np.array([50.0]))
        predicted = offsets.xCentroid[0] + offsets.xTraceBias[0]
        self.assertFloatsAlmostEqual(measured, predicted, atol=1.0e-3)

        # The skewed PSF has a significant difference between the line and trace peaks. The wing is at
        # +x, and it pulls the trace peak more than the line peak.
        self.assertLess(offsets.traceToLineX[0], -0.05)
        self.assertFloatsAlmostEqual(
            offsets.traceToLineX, offsets.xLineBias - offsets.xTraceBias, atol=1.0e-12
        )

        # With the PSF, CentroidTracesTask corrects the traces to the frame of the line peaks. We use the
        # same line centroider configuration as CentroidTracesTask (CentroidLinesConfig defaults).
        lineConfig = CentroidLinesConfig()
        offsets = calculatePsfPeakOffsets(
            psf,
            np.array([xx]),
            np.array([50.0]),
            footprintHeight=lineConfig.footprintHeight,
            footprintWidth=lineConfig.footprintWidth,
            centroidControl=lineConfig.centroider.makeControl(),
            centroidPsf=makeGaussianPsf(lineConfig.fwhm, lineConfig.kernelSize),
            peakSearch=lineConfig.peakSearch,
        )
        task.config.doCorrectPsf = True
        task.config.psfNumRows = 5
        corrected = task.run(makeExposure(maskedImage), detMap, psf=psf)
        self.assertEqual(len(corrected), len(lines))
        self.assertTrue(task.metadata["psfCorrected"])
        self.assertEqual(task.metadata["psfCorrectionNumInvalid"], 0)
        # The correction preserves the column type (x,y arrays must be of the same type for C++ functions)
        self.assertEqual(corrected.x.dtype, lines.x.dtype)
        self.assertEqual(corrected.x.dtype, corrected.y.dtype)
        self.assertFloatsAlmostEqual(corrected.x - lines.x, offsets.traceToLineX[0], atol=2.0e-3)
        self.assertFloatsAlmostEqual(
            np.median(corrected.x), offsets.xCentroid[0] + offsets.xLineBias[0], atol=2.0e-3
        )

        # Without correction
        task.config.doCorrectPsf = False
        uncorrected = task.run(makeExposure(maskedImage), detMap, psf=psf)
        self.assertFloatsEqual(uncorrected.x, lines.x)
        self.assertFalse(task.metadata["psfCorrected"])

    def testNonFinite(self):
        """Non-finite positions give NaN"""
        psf = GaussianPsf(25, 25, 1.3)
        offsets = calculatePsfPeakOffsets(psf, np.array([np.nan, 100.0]), np.array([100.0, 100.0]))
        self.assertTrue(np.isnan(offsets.traceToLineX[0]))
        self.assertTrue(np.isfinite(offsets.traceToLineX[1]))
        offsets = calculatePsfPeakOffsets(psf, np.array([]), np.array([]))
        self.assertEqual(len(offsets.traceToLineX), 0)


class TracePeakCorrectionTestCase(lsst.utils.tests.TestCase):
    """Tests of `pfs.drp.stella.centroidBias.TracePeakCorrection`"""

    def setUp(self):
        self.fiberId = np.array([1, 11, 21, 51])
        self.rows = np.linspace(10.0, 1990.0, 10)

    def function(self, fiberId, row):
        """Linear in fiberId and cubic in row: reproduced by the interpolation"""
        rr = row / 2000.0
        return 0.01 + 1.0e-3 * fiberId + 0.02 * rr - 0.03 * rr**2 + 0.01 * rr**3

    def testInterpolation(self):
        """Interpolation reproduces a function that is linear/cubic"""
        fiberGrid, rowGrid = np.meshgrid(self.fiberId, self.rows, indexing="ij")
        correction = TracePeakCorrection(self.fiberId, self.rows, self.function(fiberGrid, rowGrid))
        rng = np.random.RandomState(12345)
        fiberId = rng.randint(1, 52, size=100)
        row = rng.uniform(10.0, 1990.0, size=100)
        self.assertFloatsAlmostEqual(correction(fiberId, row), self.function(fiberId, row), atol=1.0e-10)

        # Beyond the grid, we use the value at the edge
        self.assertFloatsAlmostEqual(correction(100, 1000.0), self.function(51, 1000.0), atol=1.0e-10)
        self.assertFloatsAlmostEqual(correction(11, 0.0), self.function(11, 10.0), atol=1.0e-10)

        # Broadcasting
        self.assertEqual(correction(np.array([1, 11]), 500.0).shape, (2,))
        self.assertEqual(correction(np.array([[1, 11]]), np.array([[500.0, 600.0]])).shape, (1, 2))

    def testFill(self):
        """Non-finite values are filled"""
        fiberGrid, rowGrid = np.meshgrid(self.fiberId, self.rows, indexing="ij")
        dx = self.function(fiberGrid, rowGrid)
        dx[1, :] = np.nan  # A whole fiber: interpolated linearly between fibers
        dx[2, 0] = np.nan  # End of a fiber: nearest value
        dx[3, 4] = np.nan  # Middle of a fiber: linear interpolation in row
        correction = TracePeakCorrection(self.fiberId, self.rows, dx)
        # Fiber 11 is interpolated from fibers 1 and 21, so skip the first row (filled for fiber 21)
        self.assertFloatsAlmostEqual(
            correction(11, self.rows[1:]), self.function(11, self.rows[1:]), atol=1.0e-10
        )
        self.assertFloatsAlmostEqual(correction(21, self.rows[0]), dx[2, 1], atol=1.0e-10)
        self.assertFloatsAlmostEqual(correction(51, self.rows[4]), 0.5 * (dx[3, 3] + dx[3, 5]), atol=1.0e-10)

        with self.assertRaises(RuntimeError):
            TracePeakCorrection(self.fiberId, self.rows, np.full_like(dx, np.nan))
        with self.assertRaises(ValueError):
            TracePeakCorrection(self.fiberId, self.rows, dx[:, :-1])

    def testFromPsf(self):
        """Construction from a PSF model"""
        psf = makeSkewedPsf()
        config = SyntheticConfig()
        config.width = 300
        config.height = 200
        detMap = makeSyntheticDetectorMap(config)
        correction = TracePeakCorrection.fromPsf(psf, detMap, numFibers=3, numRows=5, margin=20)
        self.assertEqual(len(correction.fiberId), 3)
        self.assertEqual(len(correction.rows), 5)
        # The PSF doesn't vary, so neither does the correction, except for the sub-pixel phase
        expected = calculatePsfPeakOffsets(psf, np.array([100.0]), np.array([100.0])).traceToLineX[0]
        values = correction(detMap.fiberId, 100.0)
        self.assertFloatsAlmostEqual(values, expected, atol=0.02)

        grid = makeFiberRowGrid(detMap, 3, 5, 20, roundRows=True)
        self.assertFloatsEqual(grid.fiberId, correction.fiberId)
        self.assertFloatsEqual(grid.rows, correction.rows)
        self.assertEqual(grid.xx.shape, (3, 5))
        self.assertFloatsAlmostEqual(grid.xx[:, 0], detMap.getXCenter(grid.fiberId, np.full(3, grid.rows[0])))
        self.assertEqual(correction.numInvalid, 0)

    def testFromPsfRowRange(self):
        """Rows outside the reliable range take the nearest reliable value"""
        psf = PositionDependentPsf()
        config = SyntheticConfig()
        config.width = 300
        config.height = 200
        detMap = makeSyntheticDetectorMap(config)
        kwargs = dict(numFibers=3, numRows=8, margin=20, numPhases=1)
        full = TracePeakCorrection.fromPsf(psf, detMap, **kwargs)
        rowRange = (60.0, 140.0)
        restricted = TracePeakCorrection.fromPsf(psf, detMap, rowRange=rowRange, **kwargs)
        inside = (full.rows >= rowRange[0]) & (full.rows <= rowRange[1])
        self.assertEqual(restricted.numInvalid, 3 * np.sum(~inside))
        self.assertFloatsAlmostEqual(restricted.dx[:, inside], full.dx[:, inside], atol=1.0e-12)
        self.assertTrue(np.all(np.isnan(restricted.dx[:, ~inside])))
        first = full.rows[inside][0]
        last = full.rows[inside][-1]
        fiberId = full.fiberId
        self.assertFloatsAlmostEqual(restricted(fiberId, full.rows[0]), full(fiberId, first), atol=1.0e-12)
        self.assertFloatsAlmostEqual(restricted(fiberId, full.rows[-1]), full(fiberId, last), atol=1.0e-12)
        # The correction varies in rows, so this is a real test
        self.assertGreater(np.max(np.abs(full.dx[:, 0] - full.dx[:, inside][:, 0])), 1.0e-3)

        with self.assertRaises(RuntimeError):
            TracePeakCorrection.fromPsf(psf, detMap, rowRange=(1000.0, 2000.0), **kwargs)

    def testFromPsfNegativity(self):
        """Grid points where the PSF core is negative are interpolated"""
        psf = PositionDependentPsf(negativeAbove=100.0)
        config = SyntheticConfig()
        config.width = 300
        config.height = 200
        detMap = makeSyntheticDetectorMap(config)
        kwargs = dict(numFibers=3, numRows=8, margin=20, numPhases=1)
        correction = TracePeakCorrection.fromPsf(psf, detMap, maxCoreNegativity=0.02, **kwargs)
        bad = correction.rows > 100.0
        self.assertEqual(correction.numInvalid, 3 * np.sum(bad))
        self.assertTrue(np.all(np.isnan(correction.dx[:, bad])))
        self.assertTrue(np.all(np.isfinite(correction.dx[:, ~bad])))
        last = correction.rows[~bad][-1]
        self.assertFloatsAlmostEqual(
            correction(correction.fiberId, 180.0), correction(correction.fiberId, last), atol=1.0e-12
        )

        # Without the limit, nothing is rejected
        correction = TracePeakCorrection.fromPsf(psf, detMap, **kwargs)
        self.assertEqual(correction.numInvalid, 0)

    def testFromPsfMaxCorrection(self):
        """Grid points with an excessive correction are interpolated"""
        psf = PositionDependentPsf()
        config = SyntheticConfig()
        config.width = 300
        config.height = 200
        detMap = makeSyntheticDetectorMap(config)
        kwargs = dict(numFibers=3, numRows=8, margin=20, numPhases=1)
        full = TracePeakCorrection.fromPsf(psf, detMap, **kwargs)
        self.assertEqual(full.numInvalid, 0)
        # A limit between the smallest and largest corrections rejects the large ones
        magnitude = np.abs(full.dx)
        limit = 0.5 * (magnitude.min() + magnitude.max())
        bad = magnitude > limit
        self.assertTrue(np.any(bad) and not np.all(bad))
        limited = TracePeakCorrection.fromPsf(psf, detMap, maxCorrection=limit, **kwargs)
        self.assertEqual(limited.numInvalid, np.sum(bad))
        self.assertTrue(np.all(np.isnan(limited.dx[bad])))
        self.assertFloatsAlmostEqual(limited.dx[~bad], full.dx[~bad], atol=1.0e-12)
        # The filled values come from the reliable ones, so are within their range
        values = limited(full.fiberId[:, np.newaxis], full.rows[np.newaxis, :])
        self.assertLessEqual(np.max(np.abs(values)), np.max(magnitude[~bad]) + 1.0e-12)

        # A generous limit rejects nothing
        limited = TracePeakCorrection.fromPsf(psf, detMap, maxCorrection=10.0, **kwargs)
        self.assertEqual(limited.numInvalid, 0)


class PositionDependentPsf(ImagePsf):
    """PSF whose x asymmetry varies with row

    Optionally, the core has a negative pixel above some row.
    """

    def __init__(self, negativeAbove=None):
        super().__init__()
        self._negativeAbove = negativeAbove

    def _getPsf(self, position):
        psf = makeSkewedPsf(wingAmplitude=0.05 + 0.3 * position.getY() / 200.0)
        if self._negativeAbove is None or position.getY() <= self._negativeAbove:
            return psf
        image = psf.computeKernelImage(Point2D(0, 0))
        center = image.getDimensions() // 2
        image.array[center.getY(), center.getX() + 2] = -0.1 * image.array.max()
        return KernelPsf(FixedKernel(image))

    def __deepcopy__(self, meta=None):
        return PositionDependentPsf(self._negativeAbove)

    def _doComputeKernelImage(self, position, color=None):
        return self._getPsf(position).computeKernelImage(position)

    def _doComputeImage(self, position, color=None):
        return self._getPsf(position).computeImage(position)

    def _doComputeBBox(self, position, color=None):
        return self._getPsf(position).computeBBox(position)


class PsfReliabilityTestCase(lsst.utils.tests.TestCase):
    """Tests of getPsfCandidateRowRange and measurePsfCoreNegativity"""

    def testRowRange(self):
        psf = GaussianPsf(25, 25, 1.5)
        self.assertIsNone(getPsfCandidateRowRange(psf))
        stars = [
            types.SimpleNamespace(image_pos=types.SimpleNamespace(x=10.0, y=yy)) for yy in (30.0, 5.0, 70.0)
        ]
        fake = types.SimpleNamespace(_piffResult=types.SimpleNamespace(stars=stars))
        self.assertEqual(getPsfCandidateRowRange(fake), (5.0, 70.0))

        # Unwraps a ConvolvedPsf
        kernel = FixedKernel(GaussianPsf(5, 5, 0.5).computeKernelImage(Point2D(0, 0)))
        convolved = ConvolvedPsf(psf, kernel)
        self.assertIsNone(getPsfCandidateRowRange(convolved))

    def testNegativity(self):
        psf = GaussianPsf(25, 25, 1.5)
        values = measurePsfCoreNegativity(psf, np.array([10.0, np.nan]), np.array([20.0, 20.0]))
        self.assertGreaterEqual(values[0], 0.0)
        self.assertTrue(np.isnan(values[1]))

        negative = PositionDependentPsf(negativeAbove=0.0)
        values = measurePsfCoreNegativity(negative, np.array([10.0]), np.array([20.0]))
        self.assertFloatsAlmostEqual(values[0], -0.1, rtol=1.0e-6)


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    runTests(globals())
