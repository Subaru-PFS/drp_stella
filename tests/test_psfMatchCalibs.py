import unittest.mock

import numpy as np

import lsst.utils.tests
import lsst.afw.image as afwImage
import lsst.afw.math as afwMath
from lsst.afw.detection import GaussianPsf
from lsst.geom import Box2D, Point2D, Point2I
from lsst.pipe.base import Struct

from pfs.datamodel import CalibIdentity
from pfs.drp.stella import PolynomialDistortion
from pfs.drp.stella import ReferenceLine, ReferenceLineSet, ReferenceLineSource, ReferenceLineStatus
from pfs.drp.stella.centroidLines import CentroidLinesTask
from pfs.drp.stella.convolvedPsf import ConvolvedPsf
from pfs.drp.stella.fiberProfile import FiberProfile
from pfs.drp.stella.fiberProfileSet import FiberProfileSet
from pfs.drp.stella.pipelines.lookups import lookupDatasetsForArm
from pfs.drp.stella.pipelines.calibsForVisit import CalibsForVisitConfig, CalibsForVisitConnections
from pfs.drp.stella.psfMatchCalibs import PsfMatchCalibsConnections, PsfMatchCalibsTask
from pfs.drp.stella.psfMatchCalibs import PsfMatchCheckError, PsfMatchChecks
from pfs.drp.stella.psfMatchCalibs import addOpticsDistortion, convolveFiberProfile, selectReferenceVisit
from pfs.drp.stella.synthetic import (
    SyntheticConfig,
    addNoiseToImage,
    makeSpectrumImage,
    makeSyntheticArc,
    makeSyntheticDetectorMap,
    makeSyntheticFlat,
)
from pfs.drp.stella.tests.utils import methodParameters, runTests

display = None


def makeDeltaKernel(size: int, dx: int, dy: int) -> afwMath.Kernel:
    """Make a kernel that shifts the image

    Parameters
    ----------
    size : `int`
        Width and height of kernel (odd).
    dx, dy : `int`
        Offset of the delta function from the kernel center.

    Returns
    -------
    kernel : `lsst.afw.math.Kernel`
        Delta-function kernel.
    """
    image = afwImage.ImageD(size, size)
    image.array[size // 2 + dy, size // 2 + dx] = 1.0
    return afwMath.FixedKernel(image)


def makeGaussianKernel(width: int, height: int, sigma: float) -> afwMath.Kernel:
    """Make a kernel that is Gaussian in x and a delta function in y

    Parameters
    ----------
    width, height : `int`
        Dimensions of kernel (odd).
    sigma : `float`
        Gaussian sigma in x (pixels).

    Returns
    -------
    kernel : `lsst.afw.math.Kernel`
        Gaussian kernel.
    """
    image = afwImage.ImageD(width, height)
    xx = np.arange(width) - width // 2
    image.array[height // 2, :] = np.exp(-0.5 * (xx / sigma) ** 2)
    image.array /= image.array.sum()
    return afwMath.FixedKernel(image)


def makeVaryingKernel(size: int, bbox) -> afwMath.Kernel:
    """Make a spatially-varying kernel

    The kernel is a combination of a central delta function and a delta
    function offset by one pixel in x and y, with the relative weights
    varying linearly over the image.

    Parameters
    ----------
    size : `int`
        Width and height of kernel (odd).
    bbox : `lsst.geom.Box2I`
        Bounding box of image.

    Returns
    -------
    kernel : `lsst.afw.math.LinearCombinationKernel`
        Spatially-varying kernel.
    """
    center = size // 2
    basisList = [
        afwMath.DeltaFunctionKernel(size, size, Point2I(center, center)),
        afwMath.DeltaFunctionKernel(size, size, Point2I(center + 1, center + 1)),
    ]
    # Weights vary from 0.1 to 0.3 for the offset delta function
    width = bbox.getWidth()
    height = bbox.getHeight()
    offsetFunc = afwMath.PolynomialFunction2D([0.1, 0.1 / width, 0.1 / height])
    centerFunc = afwMath.PolynomialFunction2D([0.9, -0.1 / width, -0.1 / height])
    return afwMath.LinearCombinationKernel(basisList, [centerFunc, offsetFunc])


def makeAsymmetricKernel(size: int, offset: int, weight: list[float]) -> afwMath.Kernel:
    """Make a kernel that is asymmetric in x

    The kernel is a combination of a central delta function and a delta
    function offset in x, so the peak and the centroid of an image convolved
    with it move by different amounts.

    Parameters
    ----------
    size : `int`
        Width and height of kernel (odd).
    offset : `int`
        Offset in x of the second delta function from the kernel center.
    weight : `list` of `float`
        Coefficients of the polynomial (``a + b*x + c*y``, or just ``a``) for
        the weight of the offset delta function.

    Returns
    -------
    kernel : `lsst.afw.math.LinearCombinationKernel`
        Asymmetric kernel.
    """
    center = size // 2
    basisList = [
        afwMath.DeltaFunctionKernel(size, size, Point2I(center, center)),
        afwMath.DeltaFunctionKernel(size, size, Point2I(center + offset, center)),
    ]
    centerWeight = [1.0 - weight[0]] + [-coeff for coeff in weight[1:]]
    funcList = [afwMath.PolynomialFunction2D(centerWeight), afwMath.PolynomialFunction2D(weight)]
    return afwMath.LinearCombinationKernel(basisList, funcList)


class PsfMatchCalibsTestCase(lsst.utils.tests.TestCase):
    def setUp(self):
        self.synthConfig = SyntheticConfig()
        self.detectorMap = makeSyntheticDetectorMap(self.synthConfig, 650.0, 950.0)
        self.psf = GaussianPsf(17, 17, 1.3)
        self.identity = CalibIdentity("2026-01-01", 1, "r", 12345)
        config = PsfMatchCalibsTask.ConfigClass()
        config.referenceIsLater = True
        config.numFibers = 10
        config.numRows = 10
        config.distortionOrder = 2
        self.task = PsfMatchCalibsTask(config=config)

    def adjustDetectorMap(self, kernel):
        """Measure peak shifts and adjust the detectorMap"""
        shifts = self.task.measurePeakShifts(kernel, self.psf, self.detectorMap)
        fit = self.task.fitDistortion(self.detectorMap, shifts)
        newDetectorMap = addOpticsDistortion(self.detectorMap, fit.distortion)
        self.task.checkDetectorMap(self.detectorMap, newDetectorMap, shifts, fit)
        return newDetectorMap, shifts

    def calculatePositionChange(self, newDetectorMap, shifts):
        """Calculate change in position for fixed fiberId,wavelength"""
        wavelength = self.detectorMap.findWavelength(shifts.fiberId, shifts.row).astype(float)
        oldPoints = self.detectorMap.findPoint(shifts.fiberId, wavelength)
        newPoints = newDetectorMap.findPoint(shifts.fiberId, wavelength)
        return newPoints - oldPoints

    def testAddOpticsDistortion(self):
        """Test that addOpticsDistortion shifts the positions"""
        bbox = Box2D(self.detectorMap.bbox)
        numCoeff = PolynomialDistortion.getNumDistortionForOrder(1)
        xCoeff = np.zeros(numCoeff, dtype=float)
        yCoeff = np.zeros(numCoeff, dtype=float)
        xCoeff[0] = 0.5
        yCoeff[0] = -0.25
        distortion = PolynomialDistortion(1, bbox, xCoeff, yCoeff)
        newDetectorMap = addOpticsDistortion(self.detectorMap, distortion)

        fiberId = self.detectorMap.fiberId
        for ff in fiberId:
            wavelength = self.detectorMap.getWavelength(ff)[::100].astype(float)
            oldPoints = self.detectorMap.findPoint(ff, wavelength)
            newPoints = newDetectorMap.findPoint(ff, wavelength)
            self.assertFloatsAlmostEqual(newPoints[:, 0] - oldPoints[:, 0], 0.5, atol=1.0e-3)
            self.assertFloatsAlmostEqual(newPoints[:, 1] - oldPoints[:, 1], -0.25, atol=1.0e-3)

    def testDeltaKernel(self):
        """Test that a delta-function kernel shifts the detectorMap

        A delta function offset by +1 pixel in x moves the image by -1 pixel
        in x (because convolution is actually a correlation). The PSF is
        unchanged, so the peak-to-centroid bias is unchanged.
        """
        kernel = makeDeltaKernel(5, 1, 0)
        newDetectorMap, shifts = self.adjustDetectorMap(kernel)
        self.assertFloatsAlmostEqual(shifts.dxCentroid, -1.0, atol=1.0e-12)
        self.assertFloatsAlmostEqual(shifts.dyCentroid, 0.0, atol=1.0e-12)
        self.assertFloatsAlmostEqual(shifts.dx, -1.0, atol=1.0e-3)
        self.assertFloatsAlmostEqual(shifts.dy, 0.0, atol=1.0e-3)
        diff = self.calculatePositionChange(newDetectorMap, shifts)
        self.assertFloatsAlmostEqual(diff[:, 0], -1.0, atol=2.0e-3)
        self.assertFloatsAlmostEqual(diff[:, 1], 0.0, atol=2.0e-3)

    def testVaryingKernel(self):
        """Test that a spatially-varying kernel shifts the detectorMap

        The kernel is asymmetric, so the peak-to-centroid bias changes.
        """
        kernel = makeVaryingKernel(5, self.detectorMap.bbox)
        newDetectorMap, shifts = self.adjustDetectorMap(kernel)

        # Centroid shift is minus the weight of the offset delta function
        weight = 0.1 + 0.1 * shifts.xx / self.detectorMap.bbox.getWidth()
        weight += 0.1 * shifts.yy / self.detectorMap.bbox.getHeight()
        self.assertFloatsAlmostEqual(shifts.dxCentroid, -weight, atol=1.0e-12)
        self.assertFloatsAlmostEqual(shifts.dyCentroid, -weight, atol=1.0e-12)

        # Peak moves less than the centroid: the peak is dominated by the central delta function
        self.assertTrue(np.all(np.abs(shifts.dx) < np.abs(shifts.dxCentroid)))

        # The bias has some high-frequency structure (presumably from the pixel phase) that the
        # polynomial distortion cannot follow.
        diff = self.calculatePositionChange(newDetectorMap, shifts)
        self.assertFloatsAlmostEqual(diff[:, 0], shifts.dx, atol=1.0e-2)
        self.assertFloatsAlmostEqual(diff[:, 1], shifts.dy, atol=1.0e-2)
        self.assertLess(np.std(diff[:, 0] - shifts.dx), 4.0e-3)
        self.assertLess(np.std(diff[:, 1] - shifts.dy), 4.0e-3)

    def testProfileDeltaKernel(self):
        """Test that a shifted profile with a delta-function kernel is unchanged

        The delta-function kernel shifts the profile by -1 pixel, and the trace
        moves by -1 pixel, so the profile relative to the trace is unchanged.
        """
        profile = FiberProfile.makeGaussian(1.5, self.synthConfig.height, 5, 10)
        kernel = makeDeltaKernel(5, 1, 0)
        xOld = np.full(len(profile.rows), 100.0)
        xNew = xOld - 1.0
        convolved = convolveFiberProfile(profile, kernel, xOld, xNew)
        # Values within a pixel of the edge are lost by the shift
        interior = np.abs(profile.index) < profile.radius
        self.assertFloatsAlmostEqual(
            convolved.profiles.data[:, interior], profile.profiles.data[:, interior], atol=1.0e-12
        )

    def testProfileGaussianKernel(self):
        """Test convolving a Gaussian profile with a Gaussian kernel"""
        sigma = 1.5
        kernelSigma = 1.0
        shift = 0.3
        profile = FiberProfile.makeGaussian(sigma, self.synthConfig.height, 8, 10)
        kernel = makeGaussianKernel(9, 3, kernelSigma)
        xOld = np.full(len(profile.rows), 100.0)
        xNew = xOld - shift
        convolved = convolveFiberProfile(profile, kernel, xOld, xNew)
        for values in convolved.profiles:
            values = values.filled(0.0)
            norm = values.sum()
            centroid = np.sum(values * profile.index) / norm
            variance = np.sum(values * (profile.index - centroid) ** 2) / norm
            # Profile is relative to the new trace, which moved by -shift
            self.assertFloatsAlmostEqual(centroid, shift, atol=1.0e-3)
            self.assertFloatsAlmostEqual(variance, sigma**2 + kernelSigma**2, rtol=1.0e-2)

    def testAdjustFiberProfiles(self):
        """Test adjustFiberProfiles"""
        profile = FiberProfile.makeGaussian(1.5, self.synthConfig.height, 5, 10)
        profiles = FiberProfileSet({ff: profile.copy() for ff in self.detectorMap.fiberId}, self.identity)
        kernel = makeDeltaKernel(5, 1, 0)
        newDetectorMap, _ = self.adjustDetectorMap(kernel)
        visitInfo = afwImage.VisitInfo()
        newProfiles = self.task.adjustFiberProfiles(
            profiles, kernel, self.detectorMap, newDetectorMap, self.identity, visitInfo
        )
        self.assertEqual(set(newProfiles.fiberId), set(profiles.fiberId))
        for ff in profiles:
            # Not exact, because the detectorMap shift is fit
            self.assertFloatsAlmostEqual(
                newProfiles[ff].profiles.data, profiles[ff].profiles.data, atol=2.0e-3
            )

    def measureArcLines(self, fiberProfiles, detectorMap):
        """Centroid lines on an arc constructed from the fiber profiles

        Each line is the fiber trace multiplied by a Gaussian in the spectral
        direction with the same width as the PSF, so for a Gaussian profile it
        is the realised PSF.

        Parameters
        ----------
        fiberProfiles : `pfs.drp.stella.FiberProfileSet`
            Profiles of fibers.
        detectorMap : `pfs.drp.stella.DetectorMap`
            Mapping from fiberId,wavelength to x,y.

        Returns
        -------
        dx, dy : `numpy.ndarray` of `float`
            Measured line positions minus positions from the detectorMap.
        """
        sigma = self.psf.getSigma()
        rows = np.arange(self.synthConfig.height, dtype=float)
        lineRows = np.arange(50, self.synthConfig.height - 50, 40, dtype=float)
        spectrum = np.zeros_like(rows)
        for yy in lineRows:
            spectrum += 1.0e5 * np.exp(-0.5 * ((rows - yy) / sigma) ** 2)
        middle = self.detectorMap.fiberId[self.detectorMap.getNumFibers() // 2]
        referenceLines = ReferenceLineSet.fromRows(
            [
                ReferenceLine(
                    description="Fake",
                    wavelength=self.detectorMap.getWavelength(middle, yy),
                    intensity=1.0e5,
                    status=ReferenceLineStatus.GOOD,
                    transition="UNKNOWN",
                    source=ReferenceLineSource.NONE,
                )
                for yy in lineRows
            ]
        )

        image = afwImage.ImageF(self.synthConfig.dims)
        for fiberTrace in fiberProfiles.makeFiberTracesFromDetectorMap(detectorMap):
            bbox = fiberTrace.trace.getBBox()
            image[bbox].array += (
                fiberTrace.trace.image.array * spectrum[bbox.getMinY() : bbox.getMaxY() + 1, np.newaxis]
            )
        exposure = afwImage.makeExposure(afwImage.makeMaskedImage(image))
        exposure.mask.set(0)
        exposure.variance.set(1.0)

        # Measure the lines as the task does, so the measurements are consistent with the peak shifts
        config = CentroidLinesTask.ConfigClass()
        config.fwhm = self.task.config.centroidLines.fwhm
        config.kernelSize = self.task.config.centroidLines.kernelSize
        config.doSubtractTraces = False
        lines = CentroidLinesTask(config=config).run(exposure, referenceLines, detectorMap)
        self.assertEqual(len(lines), detectorMap.getNumFibers() * len(lineRows))
        self.assertFalse(np.any(lines.flag))
        points = detectorMap.findPoint(lines.fiberId, lines.wavelength.astype(float))
        return lines.x - points[:, 0], lines.y - points[:, 1]

    @methodParameters(
        weight=([0.3], [0.1, 0.3 / 512, 0.0]),
        offset=(2, 3),
    )
    def testProfilePeakZeroPoint(self, weight, offset):
        """Test that the adjusted fiber profiles are referenced to the peak

        The zero-point of the fiber profiles (and the detectorMap) is the peak
        of the trace (as measured by ``SdssCentroid``), not its centroid. With
        an asymmetric kernel the two move by different amounts, so we
        construct an arc from the adjusted profiles and detectorMap, and check
        that the lines are measured at the positions in the detectorMap.

        We test a constant kernel and one that varies across the detector.
        """
        profile = FiberProfile.makeGaussian(self.psf.getSigma(), self.synthConfig.height, 8, 10)
        profiles = FiberProfileSet({ff: profile.copy() for ff in self.detectorMap.fiberId}, self.identity)

        # Reference: Gaussian profile, so the peak and centroid coincide
        dx, dy = self.measureArcLines(profiles, self.detectorMap)
        self.assertFloatsAlmostEqual(dx, 0.0, atol=5.0e-3)
        self.assertFloatsAlmostEqual(dy, 0.0, atol=5.0e-3)

        kernel = makeAsymmetricKernel(9, offset, weight)
        newDetectorMap, shifts = self.adjustDetectorMap(kernel)
        newProfiles = self.task.adjustFiberProfiles(
            profiles, kernel, self.detectorMap, newDetectorMap, self.identity, afwImage.VisitInfo()
        )

        # The test can distinguish the peak from the centroid. The peak-to-centroid difference is smaller
        # with a centroiding kernel matched to the PSF (CentroidLinesConfig.fwhm) than with a narrow one.
        self.assertTrue(np.all(shifts.dx - shifts.dxCentroid > 0.1))

        # The residual scatter is due to the pixel phase, which the polynomial distortion cannot follow.
        # For the strongly asymmetric (spatially-varying) kernel, the phase-dependent bias doesn't average
        # to zero over the sampled lines, so the mean residual is a few millipixels; this is still small
        # compared to the peak-to-centroid difference (> 0.1 pixels) that we're testing.
        dx, dy = self.measureArcLines(newProfiles, newDetectorMap)
        self.assertFloatsAlmostEqual(np.mean(dx), 0.0, atol=5.0e-3)
        self.assertFloatsAlmostEqual(dx, 0.0, atol=5.0e-2)
        self.assertFloatsAlmostEqual(dy, 0.0, atol=5.0e-3)

    def testRunWithKernel(self):
        """Test run with a provided kernel (e.g., measured for another arm)

        The kernel should be used without measuring one, so we don't need
        realistic exposures.
        """
        self.task.config.doAdjustReference = False
        self.task.config.doWarp = False
        self.task.config.doCheckTarget = False
        profile = FiberProfile.makeGaussian(1.5, self.synthConfig.height, 5, 10)
        profiles = FiberProfileSet({ff: profile.copy() for ff in self.detectorMap.fiberId}, self.identity)
        exposure = afwImage.makeExposure(afwImage.makeMaskedImage(afwImage.ImageF(self.synthConfig.dims)))
        kernel = makeDeltaKernel(5, 1, 0)

        def failPsfMatch(*args, **kwargs):
            raise AssertionError("Should not measure the PSF-matching kernel")

        self.task.psfMatch.run = failPsfMatch
        result = self.task.run(
            exposure, exposure, self.psf, self.detectorMap, profiles, self.identity, kernel=kernel
        )
        self.assertIsNone(result.psfMatch)
        self.assertIs(result.kernel, kernel)
        diff = self.calculatePositionChange(result.detectorMap, result.shifts)
        self.assertFloatsAlmostEqual(diff[:, 0], -1.0, atol=2.0e-3)
        self.assertFloatsAlmostEqual(diff[:, 1], 0.0, atol=2.0e-3)
        self.assertEqual(set(result.fiberProfiles.fiberId), set(profiles.fiberId))

        # The PSF model for the target is the reference PSF convolved with the kernel. The kernel is a
        # shifted delta function, so the PSF is unchanged (the shift isn't part of the PSF).
        self.assertIsInstance(result.psf, ConvolvedPsf)
        self.assertIs(result.psf.kernel, kernel)
        point = Point2D(123.0, 456.0)
        self.assertFloatsAlmostEqual(result.psf.getKernelShift(point).getX(), 1.0, atol=1.0e-12)
        convolved = result.psf.computeImage(point)
        original = self.psf.computeImage(point)
        self.assertFloatsAlmostEqual(
            convolved[original.getBBox()].array, original.array, atol=1.0e-12
        )
        self.assertFloatsAlmostEqual(convolved.array.sum(), original.array.sum(), atol=1.0e-12)

    def testRunMeasureKernel(self):
        """Run end-to-end, measuring the kernel with the real PsfMatchTask

        The target is the reference with a broader PSF, shifted by one pixel
        in x, so the propagated detectorMap should move by one pixel in x,
        and the kernel sum should be unity.
        """
        synth = SyntheticConfig()
        synth.width = 256
        synth.height = 256
        synth.separation = 20.0
        synth.fwhm = 3.0
        synth.gain = 1.5
        synth.readnoise = 3.0
        detectorMap = makeSyntheticDetectorMap(synth, 650.0, 950.0)

        numLines = 12
        flux = 3.0e5
        lineSigma = 1.5
        rows = np.arange(synth.height, dtype=float)
        lines = np.linspace(0, synth.height - 1, numLines + 2)[1:-1]
        profiles = np.exp(-0.5 * ((rows[np.newaxis, :] - lines[:, np.newaxis]) / lineSigma) ** 2)
        spectrum = (profiles.sum(axis=0) * flux / (lineSigma * np.sqrt(2 * np.pi))).astype(np.float32)
        spectrum += 1000.0  # Continuum, for the traces

        rng = np.random.RandomState(12345)
        exposures = []
        for visit, extraSigma, shift in ((100, 0.6, 0), (200, 1.3, 1)):
            trueImage = makeSpectrumImage(
                spectrum, synth.dims, synth.traceCenters, synth.traceOffset, synth.fwhm
            )
            image = afwImage.ImageF(trueImage.getBBox())
            control = afwMath.ConvolutionControl()
            control.setDoNormalize(True)
            kernelSize = 2 * int(4 * extraSigma) + 1
            afwMath.convolve(
                image, trueImage, afwMath.AnalyticKernel(
                    kernelSize, kernelSize, afwMath.GaussianFunction2D(extraSigma, extraSigma)
                ), control
            )
            border = ~np.isfinite(image.array)
            image.array[border] = 0.0
            image.array[:] = np.roll(image.array, shift, axis=1)
            addNoiseToImage(image, synth.gain, synth.readnoise, rng)
            mask = afwImage.Mask(image.getBBox())
            mask.set(0)
            mask.array[np.roll(border, shift, axis=1)] = mask.getPlaneBitMask("EDGE")
            variance = afwImage.ImageF(image.getBBox())
            variance.array[:] = np.maximum(image.array, 0.0) / synth.gain + synth.readnoise**2 / synth.gain**2
            exposure = afwImage.makeExposure(afwImage.makeMaskedImage(image, mask, variance))
            exposure.info.setVisitInfo(afwImage.VisitInfo(id=visit, exposureTime=100.0))
            exposures.append(exposure)

        config = PsfMatchCalibsTask.ConfigClass()
        config.referenceIsLater = True
        config.numFibers = 5
        config.numRows = 10
        config.distortionOrder = 1
        config.doAdjustReference = False
        config.doWarp = False
        config.doCheckTarget = False
        config.psfMatch.kernel["DF"].kernelSize = 15
        config.psfMatch.kernel["DF"].sizeCellX = 128
        config.psfMatch.kernel["DF"].sizeCellY = 128
        config.psfMatch.xStampSize = 48
        config.psfMatch.yStampSize = 48
        config.psfMatch.minPeakSignalToNoise = 5.0
        config.psfMatch.doContinuumFilter = False
        task = PsfMatchCalibsTask(config=config)

        psf = GaussianPsf(17, 17, np.hypot(synth.fwhm / (2 * np.sqrt(2 * np.log(2))), 0.6))
        sigma = synth.fwhm / (2 * np.sqrt(2 * np.log(2)))
        profile = FiberProfile.makeGaussian(sigma, synth.height, 5, 10)
        fiberProfiles = FiberProfileSet({ff: profile.copy() for ff in detectorMap.fiberId}, self.identity)
        result = task.run(*exposures, psf, detectorMap, fiberProfiles, self.identity)

        self.assertIsNotNone(result.psfMatch)
        self.assertEqual(result.checks.flags, [])
        wavelength = detectorMap.findWavelength(result.shifts.fiberId, result.shifts.row).astype(float)
        diff = (
            result.detectorMap.findPoint(result.shifts.fiberId, wavelength)
            - detectorMap.findPoint(result.shifts.fiberId, wavelength)
        )
        self.assertFloatsAlmostEqual(diff[:, 0], 1.0, atol=0.05)
        self.assertFloatsAlmostEqual(diff[:, 1], 0.0, atol=0.05)
        self.assertFloatsAlmostEqual(result.checks.values["KERNEL_SUM"], 1.0, atol=0.05)

    def runWithKernel(self, kernel, referenceTime=np.nan, targetTime=np.nan):
        """Run with a provided kernel, without adjusting or checking

        Parameters
        ----------
        kernel : `lsst.afw.math.Kernel`
            PSF-matching kernel.
        referenceTime, targetTime : `float`, optional
            Exposure times of the reference and target (seconds).

        Returns
        -------
        result : `lsst.pipe.base.Struct`
            Results of ``PsfMatchCalibsTask.run``.
        profiles : `pfs.drp.stella.FiberProfileSet`
            Input profiles of fibers.
        """
        self.task.config.doAdjustReference = False
        self.task.config.doWarp = False
        self.task.config.doCheckTarget = False
        profile = FiberProfile.makeGaussian(1.5, self.synthConfig.height, 5, 10)
        profiles = FiberProfileSet({ff: profile.copy() for ff in self.detectorMap.fiberId}, self.identity)
        exposures = []
        for visit, exposureTime in ((100, referenceTime), (200, targetTime)):
            exposure = afwImage.makeExposure(afwImage.makeMaskedImage(afwImage.ImageF(self.synthConfig.dims)))
            exposure.info.setVisitInfo(afwImage.VisitInfo(id=visit, exposureTime=exposureTime))
            exposures.append(exposure)
        result = self.task.run(*exposures, self.psf, self.detectorMap, profiles, self.identity, kernel=kernel)
        return result, profiles

    def testApplyCheck(self):
        """Values are checked against the fail and flag ranges"""
        checks = PsfMatchChecks()
        kwargs = dict(failRange=(0.0, 10.0), flagRange=(1.0, 5.0))
        self.task.applyCheck(checks, "GOOD", 3.0, "good", **kwargs)
        self.task.applyCheck(checks, "LOW", 0.5, "low", **kwargs)
        self.task.applyCheck(checks, "HIGH", 7.0, "high", **kwargs)
        self.task.applyCheck(checks, "NAN", np.nan, "not measured", **kwargs)
        self.task.applyCheck(checks, "ABSOLUTE", -3.0, "absolute", absolute=True, **kwargs)
        self.assertEqual(checks.values, dict(GOOD=3.0, LOW=0.5, HIGH=7.0, ABSOLUTE=-3.0))
        self.assertEqual(checks.flags, ["LOW", "HIGH"])
        for value in (-1.0, 11.0):
            with self.assertRaises(PsfMatchCheckError):
                self.task.applyCheck(checks, "FAIL", value, "fail", **kwargs)
        with self.assertRaises(PsfMatchCheckError):
            self.task.applyCheck(checks, "FAIL", -3.0, "fail", **kwargs)  # Not absolute

        # Without doFail, failures are flagged
        self.task.config.checks.doFail = False
        checks = PsfMatchChecks()
        self.task.applyCheck(checks, "FAIL", 11.0, "fail", **kwargs)
        self.assertEqual(checks.flags, ["FAIL"])

    def testCheckOffset(self):
        """The integer offset must have a good correlation peak, and not be at
        the limit of the search"""
        maxOffsetX = self.task.psfMatch.config.maxOffsetX
        maxOffsetY = self.task.psfMatch.config.maxOffsetY

        def check(peak, offset):
            checks = PsfMatchChecks()
            self.task.psfMatch.metadata["offsetPeak"] = peak
            self.task.checkOffset(Struct(offset=offset), checks)
            return checks

        checks = check(0.5, (maxOffsetX - 1, 1 - maxOffsetY))
        self.assertEqual(checks.flags, [])
        expected = dict(OFFSET_PEAK=0.5, OFFSET_X=maxOffsetX - 1, OFFSET_Y=1 - maxOffsetY)
        self.assertEqual(checks.values, expected)
        self.assertEqual(check(0.07, (0, 0)).flags, ["OFFSET_PEAK"])
        for peak, offset in (
            (0.01, (0, 0)),
            (0.5, (maxOffsetX, 0)),
            (0.5, (-maxOffsetX, 0)),
            (0.5, (0, maxOffsetY)),
        ):
            with self.subTest(peak=peak, offset=offset):
                with self.assertRaises(PsfMatchCheckError):
                    check(peak, offset)

        # Nothing to check without the offset
        self.task.psfMatch.config.doOffset = False
        self.assertEqual(check(0.01, (maxOffsetX, 0)).values, {})

    def testRunChecks(self):
        """The kernel's shift and sum are checked"""
        # Kernel sum is 1, so the exposure times should be the same
        result, _ = self.runWithKernel(makeDeltaKernel(5, 1, 0), 10.0, 10.0)
        self.assertEqual(result.checks.flags, [])
        values = result.checks.values
        self.assertFloatsAlmostEqual(values["KERNEL_SUM"], 1.0, atol=1.0e-6)
        self.assertFloatsAlmostEqual(values["KERNEL_DX"], -1.0, atol=1.0e-3)  # Delta at +dx shifts by -dx
        self.assertFloatsAlmostEqual(values["KERNEL_DY"], 0.0, atol=1.0e-3)
        self.assertFloatsAlmostEqual(values["GRID_FRACTION"], 1.0, atol=1.0e-12)
        self.assertLess(values["CHECK_XRMS"], 0.01)
        self.assertLess(values["CHECK_YRMS"], 0.01)

        # Kernel sum is inconsistent with the exposure times
        with self.assertRaises(PsfMatchCheckError):
            self.runWithKernel(makeDeltaKernel(5, 1, 0), 10.0, 100.0)
        # Unknown exposure times: the kernel sum isn't checked
        result, _ = self.runWithKernel(makeDeltaKernel(5, 1, 0))
        self.assertNotIn("KERNEL_SUM", result.checks.values)

        # Suspect shift is flagged, and recorded in the headers
        result, _ = self.runWithKernel(makeDeltaKernel(7, 3, 0), 10.0, 10.0)
        self.assertEqual(result.checks.flags, ["KERNEL_DX"])
        self.assertEqual(result.detectorMap.metadata.get("PSFMATCH_FLAGS"), "KERNEL_DX")
        self.assertEqual(result.fiberProfiles.metadata.get("PSFMATCH_FLAGS"), "KERNEL_DX")
        # Bad shift fails
        with self.assertRaises(PsfMatchCheckError):
            self.runWithKernel(makeDeltaKernel(9, 0, -4), 10.0, 10.0)

    def testRunProvenance(self):
        """The provenance and checks are recorded in the output headers"""
        self.detectorMap.metadata.set("CALIB_ID", "reference calib")
        self.detectorMap.metadata.set("PSFMATCH_STALE", "from an earlier run")
        result, profiles = self.runWithKernel(makeDeltaKernel(5, 1, 0), 10.0, 10.0)
        for header in (result.detectorMap.metadata, result.fiberProfiles.metadata):
            self.assertEqual(header.get("PSFMATCH_REF_VISIT"), 100)
            self.assertEqual(header.get("PSFMATCH_REF_CALIB_ID"), "reference calib")
            self.assertEqual(header.get("PSFMATCH_KERNEL_ARM"), self.identity.arm)
            self.assertFalse(header.get("PSFMATCH_WARP"))
            self.assertNotIn("PSFMATCH_TARGET_CALIB_ID", header)
            self.assertEqual(header.get("PSFMATCH_FLAGS"), "")
            for name, value in result.checks.values.items():
                self.assertEqual(header.get(f"PSFMATCH_{name}"), value)
        self.assertNotIn("PSFMATCH_STALE", result.detectorMap.metadata)
        # The output is a new calib
        self.assertNotEqual(result.detectorMap.metadata.get("CALIB_ID"), "reference calib")

    def testRunWithDrift(self):
        """The fiberProfiles follow the adjustment of the reference detectorMap

        The reference detectorMap is adjusted for drift since the calibs were
        measured. With an identity kernel, the target is the same as the
        reference, so the fiberProfiles should be unchanged relative to the new
        detectorMap.
        """
        self.task.config.doAdjustReference = True
        self.task.config.doWarp = False
        self.task.config.doCheckTarget = False
        profile = FiberProfile.makeGaussian(1.5, self.synthConfig.height, 5, 10)
        profiles = FiberProfileSet({ff: profile.copy() for ff in self.detectorMap.fiberId}, self.identity)
        exposure = afwImage.makeExposure(afwImage.makeMaskedImage(afwImage.ImageF(self.synthConfig.dims)))
        kernel = makeDeltaKernel(5, 0, 0)
        drift = 0.7
        referenceDetectorMap = self.makeShiftedDetectorMap([drift, 0.0, 0.0], [0.0, 0.0, 0.0])
        self.task.adjustReferenceDetectorMap = lambda *args, **kwargs: referenceDetectorMap

        result = self.task.run(
            exposure, exposure, self.psf, self.detectorMap, profiles, self.identity, kernel=kernel
        )
        for ff in self.detectorMap.fiberId:
            rows = np.array(result.fiberProfiles[ff].rows, dtype=float)
            self.assertFloatsAlmostEqual(
                result.detectorMap.getXCenter(ff, rows),
                referenceDetectorMap.getXCenter(ff, rows),
                atol=1.0e-3,
            )
            self.assertFloatsAlmostEqual(
                result.fiberProfiles[ff].profiles.filled(0.0),
                profiles[ff].profiles.filled(0.0),
                atol=1.0e-3,
            )

    def makeShiftedDetectorMap(self, dx, dy):
        """Make a detectorMap shifted relative to ours

        Parameters
        ----------
        dx, dy : `list` of `float`
            Coefficients of the shift (``a + b*x + c*y``).

        Returns
        -------
        detectorMap : `pfs.drp.stella.DetectorMap`
            Shifted detectorMap.
        """
        bbox = Box2D(self.detectorMap.bbox)
        numCoeff = PolynomialDistortion.getNumDistortionForOrder(1)
        xCoeff = np.zeros(numCoeff, dtype=float)
        yCoeff = np.zeros(numCoeff, dtype=float)
        xCoeff[:3] = dx
        yCoeff[:3] = dy
        return addOpticsDistortion(self.detectorMap, PolynomialDistortion(1, bbox, xCoeff, yCoeff))

    def testRunWithKernelWarp(self):
        """Test run with a provided kernel, and warping

        The shift of the warp (from the reference detectorMap to the target's
        calib detectorMap) is added to the full shift of the kernel, and the
        fiberProfiles (relative to the trace) are unaffected by the warp.
        """
        self.task.config.doAdjustReference = False
        self.task.config.doCheckTarget = False
        profile = FiberProfile.makeGaussian(1.5, self.synthConfig.height, 5, 10)
        profiles = FiberProfileSet({ff: profile.copy() for ff in self.detectorMap.fiberId}, self.identity)
        exposure = afwImage.makeExposure(afwImage.makeMaskedImage(afwImage.ImageF(self.synthConfig.dims)))
        kernel = makeDeltaKernel(5, 1, 0)
        targetDetectorMap = self.makeShiftedDetectorMap([2.5, 0.3, 0.0], [-5.0, 0.0, 0.5])
        targetDetectorMap.metadata.set("CALIB_ID", "target calib")
        targetDetectorMap.metadata.set("CALIB_INPUT_0", 98765)

        self.task.psfMatch.run = unittest.mock.Mock(side_effect=AssertionError("Shouldn't measure kernel"))
        with self.assertRaises(ValueError):
            # The target's detectorMap is required
            self.task.run(
                exposure, exposure, self.psf, self.detectorMap, profiles, self.identity, kernel=kernel
            )
        result = self.task.run(
            exposure,
            exposure,
            self.psf,
            self.detectorMap,
            profiles,
            self.identity,
            kernel=kernel,
            targetDetectorMap=targetDetectorMap,
        )
        shifts = result.shifts
        # Warp shift is 2.5 +/- 0.3 in x and -5.0 +/- 0.5 in y over the detector
        self.assertTrue(np.all((shifts.dxWarp > 2.1) & (shifts.dxWarp < 2.9)))
        self.assertTrue(np.all((shifts.dyWarp > -5.6) & (shifts.dyWarp < -4.4)))
        self.assertFloatsAlmostEqual(shifts.dx, shifts.dxWarp - 1.0, atol=1.0e-3)
        self.assertFloatsAlmostEqual(shifts.dy, shifts.dyWarp, atol=1.0e-3)
        self.assertFloatsAlmostEqual(shifts.dxCentroid, shifts.dxWarp - 1.0, atol=1.0e-12)
        self.assertFloatsAlmostEqual(shifts.dyCentroid, shifts.dyWarp, atol=1.0e-12)

        # The check of the kernel's shift excludes the warp (which would otherwise be flagged)
        self.assertFloatsAlmostEqual(result.checks.values["KERNEL_DX"], -1.0, atol=1.0e-3)
        self.assertFloatsAlmostEqual(result.checks.values["KERNEL_DY"], 0.0, atol=1.0e-3)
        self.assertEqual(result.checks.flags, [])
        header = result.detectorMap.metadata
        self.assertTrue(header.get("PSFMATCH_WARP"))
        self.assertEqual(header.get("PSFMATCH_TARGET_CALIB_ID"), "target calib")
        self.assertEqual(header.get("PSFMATCH_TARGET_CALIB_INPUT"), 98765)

        # The new detectorMap matches the target, except for the kernel's shift
        wavelength = self.detectorMap.findWavelength(shifts.fiberId, shifts.row).astype(float)
        newPoints = result.detectorMap.findPoint(shifts.fiberId, wavelength)
        targetPoints = targetDetectorMap.findPoint(shifts.fiberId, wavelength)
        self.assertFloatsAlmostEqual(newPoints[:, 0] - targetPoints[:, 0], -1.0, atol=2.0e-3)
        self.assertFloatsAlmostEqual(newPoints[:, 1] - targetPoints[:, 1], 0.0, atol=2.0e-3)

        # The delta-function kernel doesn't change the profiles, and the warp shouldn't either
        for ff in profiles:
            self.assertFloatsAlmostEqual(
                result.fiberProfiles[ff].profiles.data, profiles[ff].profiles.data, atol=2.0e-3
            )

    def makeTarget(self):
        """Make a synthetic arc and flat as the target, with its detectorMap

        Returns
        -------
        exposure : `lsst.afw.image.Exposure`
            Target exposure.
        detectorMap : `pfs.drp.stella.DetectorMap`
            Mapping from fiberId,wavelength to x,y for the target.
        profiles : `pfs.drp.stella.FiberProfileSet`
            Profiles of fibers.
        referenceLines : `pfs.drp.stella.ReferenceLineSet`
            Lines in the arc.
        """
        synthConfig = SyntheticConfig()
        detectorMap = makeSyntheticDetectorMap(synthConfig)
        flux = 1.0e5
        arc = makeSyntheticArc(synthConfig, numLines=20, fwhm=synthConfig.fwhm, flux=flux, addNoise=False)
        image = arc.image
        image += makeSyntheticFlat(synthConfig, flux=3.0e4, addNoise=False)
        exposure = afwImage.makeExposure(afwImage.makeMaskedImage(image))
        exposure.mask.set(0)
        exposure.variance.set(synthConfig.readnoise**2)
        fiberId = detectorMap.fiberId[detectorMap.getNumFibers() // 2]
        referenceLines = ReferenceLineSet.fromRows(
            [
                ReferenceLine(
                    description="Simulated",
                    wavelength=detectorMap.getWavelength(fiberId, yy),
                    intensity=flux,
                    status=ReferenceLineStatus.GOOD,
                    transition="UNKNOWN",
                    source=ReferenceLineSource.NONE,
                )
                for yy in arc.lines
            ]
        )
        sigma = synthConfig.fwhm / (2 * np.sqrt(2 * np.log(2)))
        profile = FiberProfile.makeGaussian(sigma, synthConfig.height, 5, 10)
        profiles = FiberProfileSet({ff: profile.copy() for ff in detectorMap.fiberId}, self.identity)
        return exposure, detectorMap, profiles, referenceLines

    def testCheckTarget(self):
        """Test that checkTarget measures the residuals from the detectorMap"""
        exposure, detectorMap, profiles, referenceLines = self.makeTarget()
        config = PsfMatchCalibsTask.ConfigClass()
        config.referenceIsLater = True
        config.centroidLines.doSubtractContinuum = False
        config.centroidLines.fwhm = SyntheticConfig().fwhm
        config.centroidTraces.doCorrectPsf = False  # No PSF model for the synthetic image
        task = PsfMatchCalibsTask(config=config)
        task.readLineList.run = unittest.mock.Mock(return_value=referenceLines)

        lines = task.checkTarget(exposure, detectorMap, profiles, None, "r")
        self.assertGreater(len(lines), 0)
        metadata = task.metadata
        self.assertGreater(metadata["targetNumLines"], 0)
        self.assertGreater(metadata["targetNumTrace"], 0)
        self.assertFloatsAlmostEqual(metadata["targetLineXMedian"], 0.0, atol=0.02)
        self.assertFloatsAlmostEqual(metadata["targetLineYMedian"], 0.0, atol=0.02)
        self.assertFloatsAlmostEqual(metadata["targetTraceXMedian"], 0.0, atol=0.02)
        softenKeys = ("targetLineXSoften", "targetLineYSoften", "targetTraceXSoften")
        for key in softenKeys:
            self.assertTrue(np.isfinite(metadata[key]), key)
            self.assertGreaterEqual(metadata[key], 0.0, key)
            self.assertLess(metadata[key], 0.05, key)

        # A detectorMap that is wrong by a shift is detected
        dx, dy = 0.5, -1.0
        bbox = Box2D(detectorMap.bbox)
        numCoeff = PolynomialDistortion.getNumDistortionForOrder(1)
        xCoeff = np.zeros(numCoeff, dtype=float)
        yCoeff = np.zeros(numCoeff, dtype=float)
        xCoeff[0] = dx
        yCoeff[0] = dy
        shifted = addOpticsDistortion(detectorMap, PolynomialDistortion(1, bbox, xCoeff, yCoeff))
        task.checkTarget(exposure, shifted, profiles, None, "r")
        metadata = task.metadata
        self.assertFloatsAlmostEqual(metadata["targetLineXMedian"], -dx, atol=0.05)
        self.assertFloatsAlmostEqual(metadata["targetLineYMedian"], -dy, atol=0.05)
        self.assertFloatsAlmostEqual(metadata["targetTraceXMedian"], -dx, atol=0.05)
        # The statistics are about the median, so a shift doesn't count as scatter
        for key in softenKeys:
            self.assertLess(metadata[key], 0.05, key)

    def testCheckTargetSignalToNoise(self):
        """Test that checkTarget excludes low signal-to-noise lines"""
        exposure, detectorMap, profiles, referenceLines = self.makeTarget()
        config = PsfMatchCalibsTask.ConfigClass()
        config.referenceIsLater = True
        config.centroidLines.doSubtractContinuum = False
        config.centroidLines.fwhm = SyntheticConfig().fwhm
        config.centroidTraces.doCorrectPsf = False  # No PSF model for the synthetic image
        config.targetMinSignalToNoise = 0.0
        task = PsfMatchCalibsTask(config=config)
        task.readLineList.run = unittest.mock.Mock(return_value=referenceLines)

        lines = task.checkTarget(exposure, detectorMap, profiles, None, "r")
        numLinesAll = task.metadata["targetNumLines"]
        numTrace = task.metadata["targetNumTrace"]
        isLine = lines.description != "Trace"
        good = isLine & ~lines.flag & (lines.status == ReferenceLineStatus.GOOD)
        good &= np.isfinite(lines.x) & np.isfinite(lines.y)
        signalToNoise = lines.flux[good] / lines.fluxErr[good]
        threshold = np.median(signalToNoise)

        task.config.targetMinSignalToNoise = threshold
        task.checkTarget(exposure, detectorMap, profiles, None, "r")
        metadata = task.metadata
        self.assertLess(metadata["targetNumLines"], numLinesAll)
        self.assertEqual(metadata["targetNumLines"], np.sum(signalToNoise > threshold))
        self.assertEqual(metadata["targetNumTrace"], numTrace)  # Traces aren't affected

    def testConnections(self):
        """The calibs are per-visit inputs, from CalibsForVisitTask"""
        config = PsfMatchCalibsTask.ConfigClass()
        config.referenceIsLater = True
        connections = PsfMatchCalibsConnections(config=config)
        for name, datasetType in (
            ("detectorMaps", "detectorMap_forVisit"),
            ("fiberProfiles", "fiberProfiles_forVisit"),
            ("psfs", "imagePsf_forVisit"),
        ):
            self.assertIn(name, connections.inputs)
            connection = getattr(connections, name)
            self.assertEqual(connection.name, datasetType)
            self.assertIn("visit", connection.dimensions)
            self.assertTrue(connection.multiple)
        # The reference-only calibs mustn't constrain the graph, or the target visit is dropped when
        # running on existing calibs (without CalibsForVisitTask in the pipeline)
        self.assertFalse(connections.detectorMaps.deferGraphConstraint)
        self.assertTrue(connections.fiberProfiles.deferGraphConstraint)
        self.assertTrue(connections.psfs.deferGraphConstraint)
        # A missing reference calib must be an error in runQuantum, rather than silently skipping the quantum
        self.assertEqual(connections.fiberProfiles.minimum, 0)
        self.assertEqual(connections.psfs.minimum, 0)
        self.assertNotIn("visitDetectorMaps", connections.prerequisiteInputs)
        self.assertEqual(connections.outputDetectorMap.name, "detectorMap_candidate")
        self.assertEqual(connections.outputFiberProfiles.name, "fiberProfiles_candidate")
        self.assertEqual(connections.outputPsf.name, "imagePsf_candidate")
        self.assertTrue(connections.outputPsf.isCalibration)
        self.assertNotIn("visit", connections.outputPsf.dimensions)

        # The calibs are written with the visit dimension
        calibConnections = CalibsForVisitConnections(config=CalibsForVisitConfig())
        self.assertEqual(calibConnections.outputDetectorMap.name, "detectorMap_forVisit")
        self.assertEqual(calibConnections.outputFiberProfiles.name, "fiberProfiles_forVisit")
        self.assertEqual(calibConnections.outputPsf.name, "imagePsf_forVisit")
        self.assertEqual(calibConnections.fiberProfiles.minimum, 0)
        self.assertEqual(calibConnections.psf.minimum, 0)

        # The optional calibs can be disabled
        calibConfig = CalibsForVisitConfig()
        calibConfig.doFiberProfiles = False
        calibConfig.doPsf = False
        calibConnections = CalibsForVisitConnections(config=calibConfig)
        self.assertEqual(calibConnections.prerequisiteInputs, {"detectorMap"})
        self.assertEqual(calibConnections.outputs, {"outputDetectorMap"})

    def testSelectReferenceVisit(self):
        """Test identifying the reference and target visits"""
        self.assertEqual(selectReferenceVisit([5, 3], True), (5, 3))
        self.assertEqual(selectReferenceVisit([5, 3], False), (3, 5))
        self.assertEqual(selectReferenceVisit([3, 5, 5], True), (5, 3))
        for visits in ([3], [3, 4, 5]):
            with self.assertRaises(RuntimeError):
                selectReferenceVisit(visits, True)

    def testKernelArmConnections(self):
        """Test the connections with and without kernelArm

        By default, we measure and write the kernel, and don't read one.
        With ``kernelArm``, we read the kernel for the other arm and don't
        write one.
        """
        config = PsfMatchCalibsTask.ConfigClass()
        config.referenceIsLater = True
        connections = PsfMatchCalibsConnections(config=config)
        self.assertNotIn("otherArmKernel", connections.prerequisiteInputs)
        self.assertIn("outputKernel", connections.outputs)

        config.kernelArm = "r"
        connections = PsfMatchCalibsConnections(config=config)
        self.assertIn("otherArmKernel", connections.prerequisiteInputs)
        self.assertNotIn("outputKernel", connections.outputs)
        self.assertIsNotNone(connections.otherArmKernel.lookupFunction)

    def testLookupDatasetsForArm(self):
        """Test that lookupDatasetsForArm searches the other arm"""
        registry = unittest.mock.MagicMock()
        registry.queryDatasets.return_value = ["ref1", "ref2"]
        dataId = dict(instrument="PFS", arm="b", spectrograph=1)
        refs = lookupDatasetsForArm("psfMatchKernel", registry, dataId, ["collection"], arm="r")
        self.assertEqual(refs, ["ref1", "ref2"])
        registry.queryDatasets.assert_called_once_with(
            "psfMatchKernel",
            collections=["collection"],
            dataId=dict(instrument="PFS", spectrograph=1, arm="r"),
            findFirst=True,
        )

    def testConfigDefaults(self):
        """Test the default configuration"""
        config = PsfMatchCalibsTask.ConfigClass()
        self.assertTrue(config.doAdjustReference)
        self.assertFalse(config.adjustReference.doSlitOffsets)
        self.assertEqual(config.psfMatch.dfKernel.spatialKernelOrder, 3)
        self.assertIsNone(config.kernelArm)

    def testConfigValidate(self):
        """Test that referenceIsLater is required"""
        config = PsfMatchCalibsTask.ConfigClass()
        with self.assertRaises(ValueError):
            config.validate()
        config.referenceIsLater = False
        config.validate()

    def testKernelDefaults(self):
        """Spatial clipping must be off, so poorly constrained regions keep their stamps"""
        config = PsfMatchCalibsTask.ConfigClass()
        self.assertEqual(config.psfMatch.dfKernel.spatialKernelOrder, 3)
        self.assertFalse(config.psfMatch.dfKernel.spatialKernelClipping)


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    runTests(globals())
