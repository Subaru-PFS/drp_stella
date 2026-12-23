import dataclasses
from functools import partial
from typing import Optional

import numpy as np
import scipy.ndimage

import lsst.afw.image as afwImage
import lsst.afw.math as afwMath
from lsst.afw.detection import Psf
from lsst.afw.image import Exposure, VisitInfo
from lsst.daf.base import PropertyList
from lsst.geom import Box2D
from lsst.pex.config import ChoiceField, Config, ConfigField, ConfigurableField, Field
from lsst.pipe.base import PipelineTask, PipelineTaskConfig, PipelineTaskConnections, Struct
from lsst.pipe.base import QuantumContext
from lsst.pipe.base.connections import InputQuantizedConnection, OutputQuantizedConnection
from lsst.pipe.base.connectionTypes import Input as InputConnection
from lsst.pipe.base.connectionTypes import Output as OutputConnection
from lsst.pipe.base.connectionTypes import PrerequisiteInput as PrerequisiteConnection

from pfs.datamodel import CalibIdentity

from .adjustDetectorMap import AdjustDetectorMapTask
from .arcLine import ArcLineSet
from .calibs import setCalibHeader
from .centroidLines import CentroidLinesTask
from .centroidTraces import CentroidTracesTask
from .convolvedPsf import ConvolvedPsf
from .datamodel import PfsConfig
from .DetectorMapContinued import DetectorMap
from .fiberProfile import FiberProfile
from .fiberProfileSet import FiberProfileSet
from .fitDetectorMap import calculateFitStatistics
from .OpticalModel import OpticsModel
from .OpticalModelDetectorMapContinued import OpticalModelDetectorMap
from .pipelines.lookups import lookupDatasetsForArm
from .PolynomialDistortionContinued import PolynomialDistortion
from .centroidBias import calculatePeakToCentroidBias, makeFiberRowGrid
from .psfMatch import PsfMatchTask, calculateFirstMoments, calculateWarpShifts
from .readLineList import ReadLineListTask
from .referenceLine import ReferenceLineStatus
from .utils.math import robustRms
from .utils.psf import makeGaussianPsf

__all__ = (
    "PsfMatchCalibsTask",
    "PsfMatchCheckError",
    "PsfMatchChecks",
    "calculatePeakShifts",
    "addOpticsDistortion",
    "convolveFiberProfile",
)


def calculatePeakShifts(
    kernel: afwMath.Kernel,
    psf: Psf,
    xx: np.ndarray,
    yy: np.ndarray,
    **kwargs,
) -> Struct:
    """Calculate the shift in peak position due to a PSF-matching kernel

    The kernel matches a reference exposure (with PSF ``psf``) to a target
    exposure. The centroid shifts by the (negative) first moment of the kernel
    (because `lsst.afw.math.convolve` is a correlation), and the peak shifts by
    that plus the change in the peak-to-centroid bias between the reference
    PSF and the reference PSF convolved by the kernel.

    Parameters
    ----------
    kernel : `lsst.afw.math.Kernel`
        PSF-matching kernel that takes the reference to the target.
    psf : `lsst.afw.detection.Psf`
        PSF of the reference exposure.
    xx, yy : `numpy.ndarray` of `float`
        Positions (in the reference) at which to calculate the shifts.
    **kwargs
        Additional arguments for `calculatePeakToCentroidBias`.

    Returns
    -------
    dx, dy : `numpy.ndarray` of `float`
        Shift in peak position from the reference to the target.
    dxCentroid, dyCentroid : `numpy.ndarray` of `float`
        Shift in centroid position from the reference to the target.
    xBiasRef, yBiasRef : `numpy.ndarray` of `float`
        Peak minus centroid for the reference.
    xBiasTarget, yBiasTarget : `numpy.ndarray` of `float`
        Peak minus centroid for the target.
    kernelSum : `numpy.ndarray` of `float`
        Sum of the kernel at each position.
    """
    moments = calculateFirstMoments(kernel, xx, yy)
    xBiasRef, yBiasRef = calculatePeakToCentroidBias(psf, xx, yy, **kwargs)
    xBiasTarget, yBiasTarget = calculatePeakToCentroidBias(psf, xx, yy, kernel, **kwargs)
    dxCentroid = -moments.x
    dyCentroid = -moments.y
    return Struct(
        dx=dxCentroid + xBiasTarget - xBiasRef,
        dy=dyCentroid + yBiasTarget - yBiasRef,
        dxCentroid=dxCentroid,
        dyCentroid=dyCentroid,
        xBiasRef=xBiasRef,
        yBiasRef=yBiasRef,
        xBiasTarget=xBiasTarget,
        yBiasTarget=yBiasTarget,
        kernelSum=moments.kernelSum,
    )


def addOpticsDistortion(
    detectorMap: DetectorMap,
    distortion: PolynomialDistortion,
    visitInfo: Optional[VisitInfo] = None,
    metadata: Optional[PropertyList] = None,
) -> OpticalModelDetectorMap:
    """Add a distortion to the optics model of a detectorMap

    The distortions of the optics model are applied in sequence on top of the
    optical model grid (in detector coordinates), and are preserved by
    `AdjustDetectorMapTask` (which replaces only the slit distortion).

    Parameters
    ----------
    detectorMap : `pfs.drp.stella.DetectorMap`
        Mapping from fiberId,wavelength to x,y. This will be converted to an
        `OpticalModelDetectorMap` if necessary.
    distortion : `pfs.drp.stella.PolynomialDistortion`
        Distortion (in detector coordinates) to add.
    visitInfo : `lsst.afw.image.VisitInfo`, optional
        Visit information for the new detectorMap. If not provided, we use the
        ``visitInfo`` of ``detectorMap``.
    metadata : `lsst.daf.base.PropertyList`, optional
        Metadata for the new detectorMap. If not provided, we use the
        ``metadata`` of ``detectorMap``.

    Returns
    -------
    detectorMap : `pfs.drp.stella.OpticalModelDetectorMap`
        Mapping from fiberId,wavelength to x,y, with the distortion applied.
    """
    detectorMap = OpticalModelDetectorMap.fromDetectorMap(detectorMap)
    optics = detectorMap.opticsModel
    newOptics = OpticsModel(
        optics.getSpatial(),
        optics.getSpectral(),
        optics.getX(),
        optics.getY(),
        [dd.clone() for dd in optics.getDistortions()] + [distortion],
    )
    return OpticalModelDetectorMap(
        detectorMap.slitModel.copy(),
        newOptics,
        detectorMap.detectorModel.copy(),
        visitInfo if visitInfo is not None else detectorMap.visitInfo,
        metadata if metadata is not None else detectorMap.metadata,
    )


def convolveFiberProfile(
    profile: FiberProfile,
    kernel: afwMath.Kernel,
    xOld: np.ndarray,
    xNew: np.ndarray,
    interpOrder: int = 3,
) -> FiberProfile:
    """Convolve a fiber profile with a PSF-matching kernel, and shift it

    For each swath, the kernel is realised at the position of the fiber
    (``xOld``, ``profile.rows``) and collapsed in y to produce a 1D kernel in
    x, normalised to unit sum. The profile is correlated with this 1D kernel
    (matching the `lsst.afw.math.convolve` convention); because the kernel is
    pixel-sampled and the profile is oversampled by an integer factor, this
    requires no interpolation. The convolved profile is then shifted so that it
    is relative to the new trace position (``xNew``), so that the modeled image
    of the fiber is the original model convolved by the kernel.

    The normalisation (``profile.norm``) is copied unchanged: the shift in the
    spectral direction is small, and the spectrum (typically from a quartz) is
    smooth.

    Parameters
    ----------
    profile : `pfs.drp.stella.FiberProfile`
        Fiber profile to convolve.
    kernel : `lsst.afw.math.Kernel`
        PSF-matching kernel.
    xOld : `numpy.ndarray` of `float`
        Trace center for each swath (``profile.rows``) in the original
        detectorMap.
    xNew : `numpy.ndarray` of `float`
        Trace center for each swath in the new detectorMap.
    interpOrder : `int`, optional
        Spline order for the sub-pixel shift.

    Returns
    -------
    convolved : `pfs.drp.stella.FiberProfile`
        Convolved and shifted fiber profile.
    """
    oversample = profile.oversample
    data = profile.profiles.filled(0.0)
    mask = np.ma.getmaskarray(profile.profiles)
    numSwaths, profileSize = data.shape
    convolved = np.zeros_like(data, dtype=float)
    newMask = np.zeros_like(mask, dtype=bool)

    image = afwImage.ImageD(kernel.getDimensions())
    center = kernel.getCtr().getX()
    for ii, (xx, yy) in enumerate(zip(xOld, profile.rows)):
        if not np.isfinite(xx) or not np.isfinite(xNew[ii]):
            newMask[ii] = True
            continue
        kernel.computeImage(image, False, float(xx), float(yy))
        kernel1d = image.array.sum(axis=0)
        kernel1d /= kernel1d.sum()

        # Correlation: convolved(u) = sum_k kernel1d[k] profile(u + k - center)
        values = np.zeros(profileSize, dtype=float)
        masked = np.zeros(profileSize, dtype=bool)
        for kk, kernelValue in enumerate(kernel1d):
            offset = (kk - center) * oversample
            if abs(offset) >= profileSize:
                continue
            if offset >= 0:
                target = slice(0, profileSize - offset)
                source = slice(offset, profileSize)
            else:
                target = slice(-offset, profileSize)
                source = slice(0, profileSize + offset)
            values[target] += kernelValue * data[ii, source]
            if kernelValue != 0:
                masked[target] |= mask[ii, source]

        # Shift so the profile is relative to the new trace: shifted(u) = convolved(u + xNew - xOld)
        traceShift = xNew[ii] - xx
        shift = -traceShift * oversample
        convolved[ii] = scipy.ndimage.shift(values, shift, order=interpOrder, mode="constant", cval=0.0)
        newMask[ii] = scipy.ndimage.shift(masked.astype(float), shift, order=1, mode="constant", cval=0.0) > 0

    convolved[newMask] = np.nan
    return FiberProfile(
        profile.radius,
        profile.oversample,
        np.array(profile.rows, copy=True),
        convolved,
        None if profile.norm is None else np.array(profile.norm, copy=True),
    )


class PsfMatchCheckError(RuntimeError):
    """Raised when the results of `PsfMatchCalibsTask` fail a check"""


@dataclasses.dataclass
class PsfMatchChecks:
    """Results of checking the results of `PsfMatchCalibsTask`

    Parameters
    ----------
    values : `dict` [`str`: `float`]
        Value of each check that was made, indexed by name.
    flags : `list` of `str`
        Names of the checks whose values are suspect (beyond the flag
        threshold).
    """

    values: dict[str, float] = dataclasses.field(default_factory=dict)
    flags: list[str] = dataclasses.field(default_factory=list)


def selectReferenceVisit(visits: list[int], referenceIsLater: bool) -> tuple[int, int]:
    """Identify the reference and target visits

    Parameters
    ----------
    visits : `list` of `int`
        Visits in the quantum; there should be two distinct visits.
    referenceIsLater : `bool`
        Is the reference the visit with the larger visit number?

    Returns
    -------
    referenceVisit, targetVisit : `int`
        Reference and target visits.
    """
    unique = sorted(set(visits))
    if len(unique) != 2:
        raise RuntimeError(f"Expected two visits (reference and target), found {unique}")
    return (unique[1], unique[0]) if referenceIsLater else (unique[0], unique[1])


class PsfMatchCalibsConnections(PipelineTaskConnections, dimensions=("instrument", "arm", "spectrograph")):
    """Connections for PsfMatchCalibsTask"""

    exposures = InputConnection(
        name="calexp",
        doc="Reference and target exposures (arcs or sky)",
        storageClass="Exposure",
        dimensions=("instrument", "visit", "arm", "spectrograph"),
        multiple=True,
    )
    pfsConfigs = PrerequisiteConnection(
        name="pfsConfig",
        doc="Top-end fiber configuration, one per visit",
        storageClass="PfsConfig",
        dimensions=("instrument", "visit"),
        multiple=True,
    )
    detectorMaps = InputConnection(
        name="detectorMap_forVisit",
        doc="Calib mapping from fiberId,wavelength to x,y valid for each visit (from CalibsForVisitTask). "
        "That for the reference is adjusted to make the output; that for the target is used for the warp "
        "(``config.doWarp``).",
        storageClass="DetectorMap",
        dimensions=("instrument", "visit", "arm", "spectrograph"),
        multiple=True,
    )
    fiberProfiles = InputConnection(
        name="fiberProfiles_forVisit",
        doc="Calib profiles of fibers valid for each visit (from CalibsForVisitTask); only that for the "
        "reference is used",
        storageClass="FiberProfileSet",
        dimensions=("instrument", "visit", "arm", "spectrograph"),
        multiple=True,
        deferGraphConstraint=True,  # Only needed for the reference
        minimum=0,  # Checked in runQuantum: a missing reference calib is an error, not "no work"
    )
    psfs = InputConnection(
        name="imagePsf_forVisit",
        doc="Calib PSF model valid for each visit (from CalibsForVisitTask); only that for the reference is "
        "used",
        storageClass="Psf",
        dimensions=("instrument", "visit", "arm", "spectrograph"),
        multiple=True,
        deferGraphConstraint=True,  # Only needed for the reference
        minimum=0,  # Checked in runQuantum: a missing reference calib is an error, not "no work"
    )
    otherArmKernel = PrerequisiteConnection(
        name="psfMatchKernel",
        doc="PSF-matching kernel measured for another arm (``config.kernelArm``), used instead of measuring "
        "one",
        storageClass="MatchingKernel",
        dimensions=("instrument", "visit", "arm", "spectrograph"),
        multiple=True,  # One per visit; runQuantum selects the target visit
    )
    outputDetectorMap = OutputConnection(
        name="detectorMap_candidate",
        doc="Mapping from fiberId,wavelength to x,y, adjusted for the target",
        storageClass="DetectorMap",
        dimensions=("instrument", "arm", "spectrograph"),
        isCalibration=True,
    )
    outputFiberProfiles = OutputConnection(
        name="fiberProfiles_candidate",
        doc="Profiles of fibers, adjusted for the target",
        storageClass="FiberProfileSet",
        dimensions=("instrument", "arm", "spectrograph"),
        isCalibration=True,
    )
    outputPsf = OutputConnection(
        name="imagePsf_candidate",
        doc="PSF model for the target: the reference PSF convolved with the PSF-matching kernel",
        storageClass="Psf",
        dimensions=("instrument", "arm", "spectrograph"),
        isCalibration=True,
    )
    outputKernel = OutputConnection(
        name="psfMatchKernel",
        doc="PSF-matching kernel from the reference to the target",
        storageClass="MatchingKernel",
        dimensions=("instrument", "visit", "arm", "spectrograph"),
        multiple=True,  # The quantum has no visit dimension; adjustQuantum selects the target visit
    )

    def __init__(self, *, config=None):
        super().__init__(config=config)
        if config is not None:
            if config.kernelArm is None:
                self.prerequisiteInputs.remove("otherArmKernel")
            else:
                lookup = partial(lookupDatasetsForArm, arm=config.kernelArm)
                self.otherArmKernel = dataclasses.replace(self.otherArmKernel, lookupFunction=lookup)
                # The kernel is the input from the other arm, so there's no need to write it again (and a task
                # can't both read and write the same dataset type).
                self.outputs.remove("outputKernel")

    def adjustQuantum(self, inputs, outputs, label, dataId):
        """Remove the reference visit from the kernel outputs

        The kernel output has a ``visit`` dimension, which isn't one of the
        quantum dimensions, so the quantum graph builder generates a kernel
        output for each visit. We only want the kernel for the target visit
        (i.e., not the reference visit).
        """
        if "outputKernel" not in outputs:
            return super().adjustQuantum(inputs, outputs, label, dataId)
        _, exposureRefs = inputs["exposures"]
        referenceVisit, _ = selectReferenceVisit(
            [ref.dataId["visit"] for ref in exposureRefs], self.config.referenceIsLater
        )
        connection, oldRefs = outputs["outputKernel"]
        newRefs = [ref for ref in oldRefs if ref.dataId["visit"] != referenceVisit]
        adjusted = {"outputKernel": (connection, newRefs)}
        outputs.update(adjusted)
        super().adjustQuantum(inputs, outputs, label, dataId)
        return {}, adjusted


class PsfMatchChecksConfig(Config):
    """Thresholds for checking the results of `PsfMatchCalibsTask`

    Each check has a threshold beyond which the task fails (raising
    `PsfMatchCheckError`), and a stricter threshold beyond which the result
    is flagged (logged, and recorded in the ``PSFMATCH_FLAGS`` header of the
    outputs). An integer offset (``PsfMatchConfig.doOffset``) at the limit
    of the search always fails.
    """

    doFail = Field(
        dtype=bool,
        default=True,
        doc="Fail if a check is beyond its failure threshold? Otherwise, it is only flagged.",
    )
    offsetPeakFail = Field(
        dtype=float,
        default=0.05,
        doc="Failure threshold for the minimum correlation coefficient at the peak of the integer offset "
        "search",
    )
    offsetPeakFlag = Field(
        dtype=float,
        default=0.1,
        doc="Flag threshold for the minimum correlation coefficient at the peak of the integer offset "
        "search",
    )
    kernelSumMinFail = Field(
        dtype=float,
        default=0.2,
        doc="Failure threshold for the minimum ratio of the kernel sum to the ratio of exposure times "
        "(target/reference)",
    )
    kernelSumMaxFail = Field(
        dtype=float,
        default=5.0,
        doc="Failure threshold for the maximum ratio of the kernel sum to the ratio of exposure times "
        "(target/reference)",
    )
    kernelSumMinFlag = Field(
        dtype=float,
        default=0.3,
        doc="Flag threshold for the minimum ratio of the kernel sum to the ratio of exposure times "
        "(target/reference)",
    )
    kernelSumMaxFlag = Field(
        dtype=float,
        default=3.0,
        doc="Flag threshold for the maximum ratio of the kernel sum to the ratio of exposure times "
        "(target/reference)",
    )
    kernelShiftFail = Field(
        dtype=float,
        default=3.5,
        doc="Failure threshold for the median shift (pixels, in x or y) of the kernel alone (excluding any "
        "warp)",
    )
    kernelShiftFlag = Field(
        dtype=float,
        default=2.5,
        doc="Flag threshold for the median shift (pixels, in x or y) of the kernel alone (excluding any "
        "warp)",
    )
    gridFractionFail = Field(
        dtype=float,
        default=0.25,
        doc="Failure threshold for the minimum fraction of grid points with a measured peak shift",
    )
    gridFractionFlag = Field(
        dtype=float,
        default=0.75,
        doc="Flag threshold for the minimum fraction of grid points with a measured peak shift",
    )
    reproductionFail = Field(
        dtype=float,
        default=0.15,
        doc="Failure threshold for the robust rms (pixels, in x or y) of the new detectorMap's reproduction "
        "of the peak shifts",
    )
    reproductionFlag = Field(
        dtype=float,
        default=0.08,
        doc="Flag threshold for the robust rms (pixels, in x or y) of the new detectorMap's reproduction of "
        "the peak shifts",
    )
    targetMedianFail = Field(
        dtype=float,
        default=0.2,
        doc="Failure threshold for the median residual (pixels) of the target lines (x or y) or traces (x) "
        "from the new detectorMap (doCheckTarget)",
    )
    targetMedianFlag = Field(
        dtype=float,
        default=0.1,
        doc="Flag threshold for the median residual (pixels) of the target lines (x or y) or traces (x) from "
        "the new detectorMap (doCheckTarget)",
    )


class PsfMatchCalibsConfig(PipelineTaskConfig, pipelineConnections=PsfMatchCalibsConnections):
    """Configuration for PsfMatchCalibsTask"""

    referenceIsLater = Field(
        dtype=bool,
        optional=True,
        default=None,
        doc="Is the reference the visit with the larger visit number (the other is the target)? Required.",
    )
    lineMode = ChoiceField(
        dtype=str,
        default="auto",
        allowed={
            "auto": "Use the line list if the target has no lamps active (i.e., sky)",
            "arc": "Don't use the line list",
            "sky": "Use the line list",
        },
        doc="Whether to use the line list when measuring the PSF-matching kernel",
    )
    kernelArm = ChoiceField(
        dtype=str,
        optional=True,
        default=None,
        allowed={"b": "blue", "r": "red", "n": "near-infrared", "m": "medium-resolution red"},
        doc="Arm whose PSF-matching kernel (measured by a previous run of this task, for the same "
        "spectrograph, reference and target) to use instead of measuring one for this arm; e.g., 'r' when "
        "processing 'b', which has few lines in sky exposures. If None, measure the kernel for this arm.",
    )
    doAdjustReference = Field(
        dtype=bool,
        default=True,
        doc="Adjust the detectorMap to the reference exposure before applying the kernel?",
    )
    doWarp = Field(
        dtype=bool,
        default=True,
        doc="Warp the target onto the reference before measuring the PSF-matching kernel, using the "
        "calib detectorMap valid for the target and the (adjusted) calib detectorMap for the reference? "
        "The kernel then measures the change since the target's calib detectorMap was made, and the shift "
        "of the warp is added to the kernel's shift. This allows large and variable shifts. A kernel for "
        "another arm (``kernelArm``) must have been measured with the same setting.",
    )
    doCheckTarget = Field(
        dtype=bool,
        default=True,
        doc="Measure lines and traces on the target, and compare them with the new detectorMap?",
    )
    targetRejection = Field(
        dtype=float,
        default=4.0,
        doc="Rejection threshold (stdev, from the errors and robust rms in quadrature) for the statistics "
        "of the target measurements (doCheckTarget)",
    )
    targetIterations = Field(
        dtype=int,
        default=3,
        doc="Number of rejection iterations for the statistics of the target measurements (doCheckTarget)",
    )
    targetMinSignalToNoise = Field(
        dtype=float,
        default=20.0,
        doc="Minimum signal-to-noise ratio (flux/fluxErr) of lines for the statistics of the target "
        "measurements (doCheckTarget); faint lines have poor (or blended) centroids. Not applied to "
        "traces.",
    )
    readLineList = ConfigurableField(target=ReadLineListTask, doc="Read line list")
    centroidLines = ConfigurableField(target=CentroidLinesTask, doc="Centroid lines on reference")
    doForceTraces = Field(dtype=bool, default=True, doc="Centroid traces on reference, even for arcs?")
    centroidTraces = ConfigurableField(target=CentroidTracesTask, doc="Centroid traces on reference")
    adjustReference = ConfigurableField(
        target=AdjustDetectorMapTask, doc="Adjust the detectorMap to the reference exposure"
    )
    psfMatch = ConfigurableField(target=PsfMatchTask, doc="Measure PSF-matching kernel")
    checks = ConfigField(dtype=PsfMatchChecksConfig, doc="Thresholds for checking the results")
    numFibers = Field(dtype=int, default=40, doc="Number of fibers in grid for measuring peak shifts")
    numRows = Field(dtype=int, default=40, doc="Number of rows in grid for measuring peak shifts")
    gridMargin = Field(dtype=int, default=20, doc="Margin from top and bottom of detector for grid (pixels)")
    distortionOrder = Field(dtype=int, default=3, doc="Polynomial order for distortion fit to peak shifts")
    rejection = Field(dtype=float, default=4.0, doc="Rejection threshold for distortion fit (stdev)")
    iterations = Field(dtype=int, default=3, doc="Number of rejection iterations for distortion fit")
    profileInterpOrder = Field(dtype=int, default=3, doc="Spline order for shifting fiber profiles")

    def setDefaults(self):
        super().setDefaults()
        # A linear spatial kernel can't follow the curvature in the change of position with focus,
        # especially at the edges of the detector
        self.psfMatch.dfKernel.spatialKernelOrder = 3
        # Where few lines constrain the spatial kernel (e.g., the ends of the n arm), spatial clipping
        # rejects stamps the model fits poorly, so the model there is unconstrained extrapolation, which
        # produces errors of up to ~1 pix in the output detectorMap.
        self.psfMatch.dfKernel.spatialKernelClipping = False

    def validate(self):
        super().validate()
        if self.referenceIsLater is None:
            raise ValueError("referenceIsLater must be set")


class PsfMatchCalibsTask(PipelineTask):
    """Adjust the detectorMap and fiberProfiles for a change in focus

    When the focus changes, both the positions and the PSF change. The arc
    line centroider measures peak positions, and the difference between the
    peak and the centroid depends on the PSF, so the change in peak positions
    may be of high order even when the change in centroid positions is low
    order.

    We measure the PSF-matching kernel from the reference exposure (with a
    known PSF model, and the same focus as the input detectorMap and
    fiberProfiles) to the target exposure. The detectorMap is first adjusted
    to the reference exposure (a low-order distortion), so that any drift
    between the input detectorMap and the reference is not inherited by the
    output. The first moment of the kernel provides the change in centroid
    positions, and the PSF model convolved with the kernel provides the change
    in the peak-to-centroid bias. The resulting change in peak positions is
    fit with a polynomial distortion that is added to the optics model of the
    detectorMap (which is referenced to peak positions). The fiberProfiles are
    convolved with the kernel, and shifted to be relative to the new (peak)
    trace positions. The PSF model for the target is the reference PSF model
    convolved with the kernel (`pfs.drp.stella.convolvedPsf.ConvolvedPsf`).

    The PSF model is also used to correct the trace centroids (which are
    measured differently from the line centroids) to the frame of the line
    peaks, when adjusting the detectorMap to the reference (with the
    reference PSF model) and when checking the target (with the target PSF
    model); see ``CentroidTracesConfig.doCorrectPsf``.

    The shift between the reference and the target can be large (several
    pixels) and vary over the detector, which a kernel of reasonable size
    can't represent. With ``config.doWarp`` (the default), the target is
    warped onto the reference before measuring the kernel. The warp uses the
    calib detectorMap valid for the target (not adjusted to the target, so
    the kernel measures the change since that detectorMap was made) and the
    adjusted calib detectorMap for the reference. The kernel then takes the
    reference to the warped target, and the inverse of the warp takes the
    warped target to the target: the shift of the warp is added to the shift
    of the kernel when measuring the change in peak positions, and removed
    when shifting the convolved fiberProfiles (since the kernel doesn't
    include it). The output is the reference's detectorMap with the
    distortion fit to these combined shifts; errors in the target's calib
    detectorMap are measured by the kernel, and so cancel.

    The blue arm has too few lines in sky exposures to measure a good kernel.
    Instead, ``config.kernelArm`` can specify another arm (e.g., ``r``) whose
    kernel (from a previous run of this task, with the same reference and
    target visits) is used in place of measuring one; it is combined with the
    PSF model, detectorMaps and fiberProfiles for this arm. The kernel is
    evaluated at the same pixel position: the same fiber is only a few tens of
    pixels from the same position in the other arm, and the kernel varies
    slowly. This assumes that the change since the calib detectorMaps for the
    target were made (focus and position) is the same in both arms, and that
    those detectorMaps are equally good in both arms. The kernel is not
    written for this arm in that case; the PSF model for the target is this
    arm's reference PSF model convolved with the other arm's kernel.

    With ``config.doCheckTarget``, lines and traces are measured on the
    target using the new detectorMap and fiberProfiles, and their residuals
    from the new detectorMap are logged: this is an independent check of the
    outputs against the data.

    The results are checked along the way (``config.checks``): the integer
    offset of the target, the kernel sum (relative to the ratio of exposure
    times), the shift of the kernel alone (excluding any warp), the fraction
    of the grid with measured peak shifts, the reproduction of the peak shifts
    by the new detectorMap, and the residuals of the target measurements. The
    task fails (`PsfMatchCheckError`) if any of these is beyond its failure
    threshold, and flags those beyond a stricter threshold. The headers of the
    output detectorMap and fiberProfiles record the provenance of the inputs,
    the checked values and the flags (``PSFMATCH_*``).

    In a pipeline, the data query should select two visits: the reference
    and the target; ``config.referenceIsLater`` says which is which. The
    calibs valid for each visit are provided by `CalibsForVisitTask`: the
    detectorMap, fiberProfiles and PSF model for the reference, and the
    detectorMap for the target. The outputs are written as candidates
    (``detectorMap_candidate``, ``fiberProfiles_candidate``,
    ``imagePsf_candidate``), which can be certified using
    ``certifyDetectorMaps.py``, ``certifyFiberProfiles.py`` and
    ``certifyImagePsfs.py``.
    """

    ConfigClass = PsfMatchCalibsConfig
    _DefaultName = "psfMatchCalibs"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.makeSubtask("readLineList")
        self.makeSubtask("centroidLines")
        self.makeSubtask("centroidTraces")
        self.makeSubtask("adjustReference")
        self.makeSubtask("psfMatch")

    def runQuantum(
        self,
        butler: QuantumContext,
        inputRefs: InputQuantizedConnection,
        outputRefs: OutputQuantizedConnection,
    ) -> None:
        """Entry point with butler I/O

        Parameters
        ----------
        butler : `QuantumContext`
            Data butler, specialised to operate in the context of a quantum.
        inputRefs : `InputQuantizedConnection`
            Container with attributes that are data references for the various
            input connections.
        outputRefs : `OutputQuantizedConnection`
            Container with attributes that are data references for the various
            output connections.
        """
        exposureRefs = inputRefs.exposures
        if len(exposureRefs) != 2:
            raise RuntimeError(f"Expected 2 exposures, found {len(exposureRefs)}")
        referenceVisit, targetVisit = selectReferenceVisit(
            [ref.dataId["visit"] for ref in exposureRefs], self.config.referenceIsLater
        )
        self.log.info("Reference visit %d, target visit %d", referenceVisit, targetVisit)
        exposureRefs = {ref.dataId["visit"]: ref for ref in exposureRefs}
        referenceRef = exposureRefs[referenceVisit]
        targetRef = exposureRefs[targetVisit]

        def getForVisit(refs, visit: int, name: str):
            """Get the dataset for a visit from a list of references"""
            selected = [ref for ref in refs if ref.dataId["visit"] == visit]
            if len(selected) != 1:
                raise RuntimeError(f"Expected one {name} for visit {visit}, found {len(selected)}")
            return butler.get(selected[0])

        pfsConfigRefs = {ref.dataId["visit"]: ref for ref in inputRefs.pfsConfigs}

        kernel = None
        if self.config.kernelArm is not None:
            kernelRefs = [ref for ref in inputRefs.otherArmKernel if ref.dataId["visit"] == targetVisit]
            if len(kernelRefs) != 1:
                raise RuntimeError(
                    f"Expected one PSF-matching kernel for arm {self.config.kernelArm} and visit "
                    f"{targetVisit}, found {len(kernelRefs)}"
                )
            kernel = butler.get(kernelRefs[0])

        if kernel is not None:
            useLineList = False  # We're not measuring the kernel
        elif self.config.lineMode == "auto":
            useLineList = not targetRef.dataId.records["visit"].lamps
        elif self.config.lineMode == "sky":
            useLineList = True
        elif self.config.lineMode == "arc":
            useLineList = False
        else:
            raise ValueError(f"Unrecognised lineMode: {self.config.lineMode}")

        # pfsConfigs are required with the line list (for excluding fibers), but are otherwise optional
        missingPfsConfig = {referenceVisit, targetVisit} - set(pfsConfigRefs)
        if useLineList and missingPfsConfig:
            raise RuntimeError(f"Missing pfsConfig for visits {sorted(missingPfsConfig)}")
        pfsConfigs = {
            visit: butler.get(pfsConfigRefs[visit]) if visit in pfsConfigRefs else None
            for visit in (referenceVisit, targetVisit)
        }

        targetDetectorMap = None
        if self.config.doWarp:
            targetDetectorMap = getForVisit(inputRefs.detectorMaps, targetVisit, "detectorMap")

        dataId = targetRef.dataId
        identity = CalibIdentity(
            obsDate=dataId.timespan.begin.to_datetime().date().isoformat(),
            spectrograph=dataId["spectrograph"],
            arm=dataId["arm"],
            visit0=targetVisit,
        )

        outputs = self.run(
            reference=butler.get(referenceRef),
            target=butler.get(targetRef),
            psf=getForVisit(inputRefs.psfs, referenceVisit, "imagePsf"),
            detectorMap=getForVisit(inputRefs.detectorMaps, referenceVisit, "detectorMap"),
            fiberProfiles=getForVisit(inputRefs.fiberProfiles, referenceVisit, "fiberProfiles"),
            identity=identity,
            referencePfsConfig=pfsConfigs[referenceVisit],
            targetPfsConfig=pfsConfigs[targetVisit],
            useLineList=useLineList,
            kernel=kernel,
            targetDetectorMap=targetDetectorMap,
        )
        butler.put(outputs.detectorMap, outputRefs.outputDetectorMap)
        butler.put(outputs.fiberProfiles, outputRefs.outputFiberProfiles)
        butler.put(outputs.psf, outputRefs.outputPsf)
        if self.config.kernelArm is not None:
            return  # No kernel output
        kernelRefs = [ref for ref in outputRefs.outputKernel if ref.dataId["visit"] == targetVisit]
        if len(kernelRefs) != 1:
            raise RuntimeError(f"Expected one kernel output for visit {targetVisit}, found {len(kernelRefs)}")
        butler.put(outputs.kernel, kernelRefs[0])

    def run(
        self,
        reference: Exposure,
        target: Exposure,
        psf: Psf,
        detectorMap: DetectorMap,
        fiberProfiles: FiberProfileSet,
        identity: CalibIdentity,
        referencePfsConfig: Optional[PfsConfig] = None,
        targetPfsConfig: Optional[PfsConfig] = None,
        useLineList: bool = False,
        kernel: Optional[afwMath.Kernel] = None,
        targetDetectorMap: Optional[DetectorMap] = None,
    ) -> Struct:
        """Adjust the detectorMap and fiberProfiles for the target

        Parameters
        ----------
        reference : `lsst.afw.image.Exposure`
            Reference exposure, with the same focus as ``psf``,
            ``detectorMap`` and ``fiberProfiles``.
        target : `lsst.afw.image.Exposure`
            Target exposure, for which to adjust the calibs.
        psf : `lsst.afw.detection.Psf`
            PSF model for the reference.
        detectorMap : `pfs.drp.stella.DetectorMap`
            Mapping from fiberId,wavelength to x,y for the reference.
        fiberProfiles : `pfs.drp.stella.FiberProfileSet`
            Profiles of fibers for the reference.
        identity : `pfs.datamodel.CalibIdentity`
            Identity of the outputs.
        referencePfsConfig, targetPfsConfig : `pfs.datamodel.PfsConfig`, optional
            Top-end configurations for the reference and target. These are
            used for excluding fibers from the kernel fit and identifying
            breaks in the comb of fibers (see `PsfMatchTask`), and the
            ``referencePfsConfig`` is used for selecting fibers when adjusting
            the detectorMap to the reference.
        useLineList : `bool`, optional
            Use the line list when measuring the PSF-matching kernel? This is
            appropriate for sky exposures.
        kernel : `lsst.afw.math.Kernel`, optional
            PSF-matching kernel from the reference to the target, to use
            instead of measuring one (e.g., measured for another arm). If
            provided, ``useLineList`` is not used. If ``config.doWarp``, this
            must have been measured with warping.
        targetDetectorMap : `pfs.drp.stella.DetectorMap`, optional
            Calib mapping from fiberId,wavelength to x,y valid for the target
            (not adjusted to the target); required if ``config.doWarp``. The
            target is warped onto the reference using this and the (adjusted)
            reference detectorMap before measuring the kernel, and the shift
            of the warp is added to that of the kernel.

        Returns
        -------
        detectorMap : `pfs.drp.stella.DetectorMap`
            Mapping from fiberId,wavelength to x,y for the target.
        referenceDetectorMap : `pfs.drp.stella.DetectorMap`
            Mapping from fiberId,wavelength to x,y for the reference.
        fiberProfiles : `pfs.drp.stella.FiberProfileSet`
            Profiles of fibers for the target.
        psf : `pfs.drp.stella.convolvedPsf.ConvolvedPsf`
            PSF model for the target.
        kernel : `lsst.afw.math.Kernel`
            PSF-matching kernel from the reference to the target.
        psfMatch : `PsfMatchResult` or `None`
            Results from PSF-matching, or `None` if the ``kernel`` was
            provided.
        shifts : `lsst.pipe.base.Struct`
            Peak shifts measured on the grid (see `measurePeakShifts`).
        fit : `lsst.pipe.base.Struct`
            Results of fitting the distortion (see `fitDistortion`).
        targetLines : `pfs.drp.stella.ArcLineSet` or `None`
            Lines and traces measured on the target with the new
            detectorMap (see `checkTarget`), or `None` if not
            ``config.doCheckTarget``.
        checks : `PsfMatchChecks`
            Results of checking the results.

        Raises
        ------
        PsfMatchCheckError
            If the results fail a check (see ``config.checks``).
        """
        if self.config.doWarp and targetDetectorMap is None:
            raise ValueError("targetDetectorMap is required for doWarp")

        # Before adjusting the reference detectorMap, which overwrites its calib headers
        provenance = self.getInputProvenance(reference, detectorMap, targetDetectorMap, identity.arm)
        checks = PsfMatchChecks()

        referenceDetectorMap = detectorMap
        if self.config.doAdjustReference:
            referenceDetectorMap = self.adjustReferenceDetectorMap(
                reference, detectorMap, fiberProfiles, referencePfsConfig, identity.arm, psf
            )
        warpDetectorMaps = (referenceDetectorMap, targetDetectorMap) if self.config.doWarp else None

        if kernel is not None:
            self.log.info("Using the provided PSF-matching kernel instead of measuring one")
            psfMatch = None
        else:
            refLines = None
            if useLineList:
                refLines = self.readLineList.run(referenceDetectorMap, target.getMetadata(), arm=identity.arm)
            psfMatch = self.psfMatch.run(
                reference,
                target,
                refLines=refLines,
                detectorMap=referenceDetectorMap,
                sourcePfsConfig=referencePfsConfig,
                targetPfsConfig=targetPfsConfig,
                sourceDetectorMap=referenceDetectorMap if self.config.doWarp else None,
                targetDetectorMap=targetDetectorMap if self.config.doWarp else None,
            )
        if psfMatch is not None:
            kernel = psfMatch.psfMatchingKernel
            self.checkOffset(psfMatch, checks)
        newPsf = ConvolvedPsf(psf, kernel)

        shifts = self.measurePeakShifts(kernel, psf, referenceDetectorMap, warpDetectorMaps)
        self.checkPeakShifts(shifts, reference, target, checks)
        fit = self.fitDistortion(referenceDetectorMap, shifts)

        metadata = referenceDetectorMap.metadata.deepCopy()
        setCalibHeader(metadata, "detectorMap", [identity.visit0], identity.toDict())
        newDetectorMap = addOpticsDistortion(referenceDetectorMap, fit.distortion, target.visitInfo, metadata)
        self.checkDetectorMap(referenceDetectorMap, newDetectorMap, shifts, fit)
        thresholds = self.config.checks
        for axis in ("x", "y"):
            self.applyCheck(
                checks,
                f"CHECK_{axis.upper()}RMS",
                self.metadata[f"check{axis.upper()}Rms"],
                f"Robust rms of the reproduction of the peak shifts in {axis}",
                failRange=(None, thresholds.reproductionFail),
                flagRange=(None, thresholds.reproductionFlag),
            )

        # The fiberProfiles are relative to the input detectorMap, but the reference detectorMap has been
        # adjusted for any drift since then, so the reference fibers are where the reference detectorMap
        # says they are. The profiles are convolved there and shifted to the new detectorMap, which makes
        # them follow the drift.
        newFiberProfiles = self.adjustFiberProfiles(
            fiberProfiles,
            kernel,
            referenceDetectorMap,
            newDetectorMap,
            identity,
            target.visitInfo,
            warpDetectorMaps,
        )

        targetLines = None
        if self.config.doCheckTarget:
            targetLines = self.checkTarget(
                target, newDetectorMap, newFiberProfiles, targetPfsConfig, identity.arm, newPsf
            )
            for name, key, description in (
                ("TARGET_LINE_DX", "targetLineXMedian", "Median x residual of target lines"),
                ("TARGET_LINE_DY", "targetLineYMedian", "Median y residual of target lines"),
                ("TARGET_TRACE_DX", "targetTraceXMedian", "Median x residual of target traces"),
            ):
                self.applyCheck(
                    checks,
                    name,
                    self.metadata[key],
                    description,
                    failRange=(None, thresholds.targetMedianFail),
                    flagRange=(None, thresholds.targetMedianFlag),
                    absolute=True,
                )

        if checks.flags:
            self.log.warning("Results are flagged as suspect: %s", " ".join(checks.flags))
        self.metadata["checkFlags"] = " ".join(checks.flags)
        for metadata in (newDetectorMap.metadata, newFiberProfiles.metadata):
            self.addProvenance(metadata, provenance, checks)

        return Struct(
            detectorMap=newDetectorMap,
            referenceDetectorMap=referenceDetectorMap,
            fiberProfiles=newFiberProfiles,
            psf=newPsf,
            kernel=kernel,
            psfMatch=psfMatch,
            shifts=shifts,
            fit=fit,
            targetLines=targetLines,
            checks=checks,
        )

    def getInputProvenance(
        self,
        reference: Exposure,
        detectorMap: DetectorMap,
        targetDetectorMap: Optional[DetectorMap],
        arm: str,
    ) -> dict[str, str | int | bool]:
        """Gather the provenance of the inputs, for the output headers

        This must be called before the reference ``detectorMap`` is adjusted,
        since that overwrites its calib headers.

        Parameters
        ----------
        reference : `lsst.afw.image.Exposure`
            Reference exposure.
        detectorMap : `pfs.drp.stella.DetectorMap`
            Calib mapping from fiberId,wavelength to x,y for the reference.
        targetDetectorMap : `pfs.drp.stella.DetectorMap`, optional
            Calib mapping from fiberId,wavelength to x,y for the target (used
            for the warp).
        arm : `str`
            Spectrograph arm in use (``b``, ``r``, ``n``, ``m``).

        Returns
        -------
        provenance : `dict` [`str`: `str`, `int` or `bool`]
            Provenance values, indexed by header keyword (without the
            ``PSFMATCH_`` prefix).
        """
        provenance: dict[str, str | int | bool] = {}
        if reference.visitInfo is not None:
            provenance["REF_VISIT"] = int(reference.visitInfo.id)
        provenance["REF_CALIB_ID"] = detectorMap.metadata.get("CALIB_ID", "unknown")
        if targetDetectorMap is not None:
            provenance["TARGET_CALIB_ID"] = targetDetectorMap.metadata.get("CALIB_ID", "unknown")
            if "CALIB_INPUT_0" in targetDetectorMap.metadata:
                provenance["TARGET_CALIB_INPUT"] = targetDetectorMap.metadata.get("CALIB_INPUT_0")
        provenance["KERNEL_ARM"] = self.config.kernelArm if self.config.kernelArm is not None else arm
        provenance["WARP"] = bool(self.config.doWarp)
        return provenance

    def addProvenance(
        self, metadata: PropertyList, provenance: dict[str, str | int | bool], checks: PsfMatchChecks
    ) -> None:
        """Record the provenance and checks in an output header

        Any ``PSFMATCH_*`` keywords inherited from the reference calib are
        removed first.

        Parameters
        ----------
        metadata : `lsst.daf.base.PropertyList`
            Header to update.
        provenance : `dict` [`str`: `str`, `int` or `bool`]
            Provenance of the inputs (from `getInputProvenance`).
        checks : `PsfMatchChecks`
            Results of checking the results.
        """
        for key in list(metadata.names()):
            if key.startswith("PSFMATCH_"):
                metadata.remove(key)
        for key, value in provenance.items():
            metadata.set(f"PSFMATCH_{key}", value)
        for key, value in checks.values.items():
            metadata.set(f"PSFMATCH_{key}", value)
        metadata.set("PSFMATCH_FLAGS", " ".join(checks.flags))

    def applyCheck(
        self,
        checks: PsfMatchChecks,
        name: str,
        value: float,
        description: str,
        failRange: tuple[float | None, float | None] = (None, None),
        flagRange: tuple[float | None, float | None] = (None, None),
        absolute: bool = False,
    ) -> None:
        """Check a value against its thresholds

        Parameters
        ----------
        checks : `PsfMatchChecks`
            Results of the checks so far; updated.
        name : `str`
            Name of the check, used for the flag and the header keyword.
        value : `float`
            Value to check. A non-finite value means it couldn't be measured,
            so it is neither checked nor recorded.
        description : `str`
            Description of the value, for messages.
        failRange, flagRange : `tuple` of `float` or `None`
            Minimum and maximum acceptable values, for failing and flagging;
            `None` for no limit.
        absolute : `bool`, optional
            Check the absolute value? The value itself is recorded.

        Raises
        ------
        PsfMatchCheckError
            If the value is outside the ``failRange`` and
            ``config.checks.doFail``.
        """
        if not np.isfinite(value):
            self.log.debug("Not checking %s: value is %s", name, value)
            return
        value = float(value)
        checks.values[name] = value
        checkValue = abs(value) if absolute else value

        def formatRange(limits: tuple[float | None, float | None]) -> str:
            low, high = limits
            prefix = "|value|" if absolute else "value"
            terms = []
            if low is not None:
                terms.append(f"{prefix} >= {low:.4g}")
            if high is not None:
                terms.append(f"{prefix} <= {high:.4g}")
            return " and ".join(terms)

        def isOutside(limits: tuple[float | None, float | None]) -> bool:
            low, high = limits
            return (low is not None and checkValue < low) or (high is not None and checkValue > high)

        if isOutside(failRange):
            message = f"{description} ({name}) = {value:.4g} fails the check {formatRange(failRange)}"
            if self.config.checks.doFail:
                raise PsfMatchCheckError(message)
            self.log.warning("%s; flagging", message)
            checks.flags.append(name)
        elif isOutside(flagRange):
            self.log.warning(
                "%s (%s) = %.4g is suspect: expected %s; flagging",
                description,
                name,
                value,
                formatRange(flagRange),
            )
            checks.flags.append(name)

    def checkOffset(self, psfMatch: Struct, checks: PsfMatchChecks) -> None:
        """Check the integer offset measured when PSF-matching

        The correlation peak must be strong enough for the offset to be
        believable, and the offset mustn't be at the limit of the search
        (where it may be beyond the limit).

        Parameters
        ----------
        psfMatch : `PsfMatchResult`
            Results from PSF-matching.
        checks : `PsfMatchChecks`
            Results of the checks so far; updated.

        Raises
        ------
        PsfMatchCheckError
            If the offset fails a check.
        """
        psfMatchConfig = self.psfMatch.config
        if not psfMatchConfig.doOffset:
            return
        thresholds = self.config.checks
        self.applyCheck(
            checks,
            "OFFSET_PEAK",
            self.psfMatch.metadata["offsetPeak"],
            "Correlation peak of the integer offset",
            failRange=(thresholds.offsetPeakFail, None),
            flagRange=(thresholds.offsetPeakFlag, None),
        )
        dx, dy = psfMatch.offset
        for axis, offset, maxOffset in (
            ("x", dx, psfMatchConfig.maxOffsetX),
            ("y", dy, psfMatchConfig.maxOffsetY),
        ):
            if maxOffset == 0:
                continue  # The offset isn't measured
            self.applyCheck(
                checks,
                f"OFFSET_{axis.upper()}",
                offset,
                f"Integer offset in {axis} (at the limit of the search)",
                failRange=(None, maxOffset - 1),
                absolute=True,
            )

    def checkPeakShifts(
        self, shifts: Struct, reference: Exposure, target: Exposure, checks: PsfMatchChecks
    ) -> None:
        """Check the peak shifts measured on the grid

        We check the fraction of the grid with measured shifts, the kernel
        sum relative to the ratio of exposure times (target/reference), and
        the median shift of the kernel alone (excluding any warp, which comes
        from the calib detectorMaps).

        Parameters
        ----------
        shifts : `lsst.pipe.base.Struct`
            Peak shifts measured on the grid (see `measurePeakShifts`).
        reference, target : `lsst.afw.image.Exposure`
            Reference and target exposures, for their exposure times.
        checks : `PsfMatchChecks`
            Results of the checks so far; updated.

        Raises
        ------
        PsfMatchCheckError
            If the peak shifts fail a check.
        """
        thresholds = self.config.checks
        good = np.isfinite(shifts.dx) & np.isfinite(shifts.dy)
        self.applyCheck(
            checks,
            "GRID_FRACTION",
            good.sum() / len(good) if len(good) > 0 else 0.0,
            "Fraction of the grid with measured peak shifts",
            failRange=(thresholds.gridFractionFail, None),
            flagRange=(thresholds.gridFractionFlag, None),
        )
        if not np.any(good):
            return

        exposureRatio = np.nan
        if reference.visitInfo is not None and target.visitInfo is not None:
            referenceTime = reference.visitInfo.exposureTime
            targetTime = target.visitInfo.exposureTime
            times = np.array([referenceTime, targetTime], dtype=float)
            if np.all(np.isfinite(times)) and np.all(times > 0):
                exposureRatio = targetTime / referenceTime
        self.applyCheck(
            checks,
            "KERNEL_SUM",
            np.median(shifts.kernelSum[good]) / exposureRatio,
            "Kernel sum relative to the ratio of exposure times",
            failRange=(thresholds.kernelSumMinFail, thresholds.kernelSumMaxFail),
            flagRange=(thresholds.kernelSumMinFlag, thresholds.kernelSumMaxFlag),
        )

        for axis, shift, warp in (("x", shifts.dx, shifts.dxWarp), ("y", shifts.dy, shifts.dyWarp)):
            self.applyCheck(
                checks,
                f"KERNEL_D{axis.upper()}",
                np.median((shift - warp)[good]),
                f"Median shift of the kernel in {axis}",
                failRange=(None, thresholds.kernelShiftFail),
                flagRange=(None, thresholds.kernelShiftFlag),
                absolute=True,
            )

    def adjustReferenceDetectorMap(
        self,
        reference: Exposure,
        detectorMap: DetectorMap,
        fiberProfiles: FiberProfileSet,
        pfsConfig: Optional[PfsConfig],
        arm: str,
        psf: Optional[Psf] = None,
    ) -> DetectorMap:
        """Adjust the detectorMap to the reference exposure

        We measure lines (and, optionally, traces) on the reference, and fit
        a low-order distortion of the detectorMap to them, so that drift
        between the input detectorMap and the reference is not inherited by
        the output.

        Parameters
        ----------
        reference : `lsst.afw.image.Exposure`
            Reference exposure.
        detectorMap : `pfs.drp.stella.DetectorMap`
            Mapping from fiberId,wavelength to x,y, approximately correct for
            the reference.
        fiberProfiles : `pfs.drp.stella.FiberProfileSet`
            Profiles of fibers, for continuum subtraction when centroiding
            lines.
        pfsConfig : `pfs.datamodel.PfsConfig`, optional
            Top-end configuration for the reference, for selecting fibers.
        arm : `str`
            Spectrograph arm in use (``b``, ``r``, ``n``, ``m``).
        psf : `lsst.afw.detection.Psf`, optional
            PSF model for the reference, for correcting the trace centroids
            to the frame of the line peaks.

        Returns
        -------
        detectorMap : `pfs.drp.stella.DetectorMap`
            Mapping from fiberId,wavelength to x,y for the reference.
        """
        fiberTraces = fiberProfiles.makeFiberTracesFromDetectorMap(detectorMap)
        refLines = self.readLineList.run(detectorMap, reference.getMetadata(), arm=arm)
        seed = reference.visitInfo.id if reference.visitInfo is not None else 0
        lines = ArcLineSet.empty()
        if len(refLines) > 0:
            lines = self.centroidLines.run(
                reference, refLines, detectorMap, pfsConfig, fiberTraces, seed=seed
            )
        if self.config.doForceTraces or not lines:
            lines.extend(
                self.centroidTraces.run(
                    reference, detectorMap, pfsConfig, psf=psf, lineConfig=self.config.centroidLines
                )
            )
        return self.adjustReference.run(detectorMap, lines, arm, reference.visitInfo, seed=seed).detectorMap

    def measurePeakShifts(
        self,
        kernel: afwMath.Kernel,
        psf: Psf,
        detectorMap: DetectorMap,
        warpDetectorMaps: Optional[tuple[DetectorMap, DetectorMap]] = None,
    ) -> Struct:
        """Measure the shifts in peak position on a grid

        Parameters
        ----------
        kernel : `lsst.afw.math.Kernel`
            PSF-matching kernel from the reference to the target.
        psf : `lsst.afw.detection.Psf`
            PSF model for the reference.
        detectorMap : `pfs.drp.stella.DetectorMap`
            Mapping from fiberId,wavelength to x,y for the reference.
        warpDetectorMaps : `tuple` of `pfs.drp.stella.DetectorMap`, optional
            Mappings from fiberId,wavelength to x,y for the reference and
            target exposures, if the target was warped onto the reference
            when measuring the kernel. The shift of the warp is added to the
            shift of the kernel.

        Returns
        -------
        fiberId : `numpy.ndarray` of `int`
            Fiber identifiers for grid points.
        row : `numpy.ndarray` of `float`
            Rows for grid points.
        xx, yy : `numpy.ndarray` of `float`
            Positions of grid points.
        dx, dy : `numpy.ndarray` of `float`
            Shift in peak position from the reference to the target.
        dxCentroid, dyCentroid : `numpy.ndarray` of `float`
            Shift in centroid position from the reference to the target.
        xBiasRef, yBiasRef : `numpy.ndarray` of `float`
            Peak minus centroid for the reference.
        xBiasTarget, yBiasTarget : `numpy.ndarray` of `float`
            Peak minus centroid for the target.
        kernelSum : `numpy.ndarray` of `float`
            Sum of the kernel at each position.
        dxWarp, dyWarp : `numpy.ndarray` of `float`
            Shift of the warp (included in ``dx``, ``dy``, ``dxCentroid``
            and ``dyCentroid``); zero if not warped.
        """
        grid = makeFiberRowGrid(
            detectorMap, self.config.numFibers, self.config.numRows, self.config.gridMargin
        )
        fiberId, row = np.meshgrid(grid.fiberId, grid.rows, indexing="ij")
        xx = grid.xx.flatten()
        select = np.isfinite(xx)
        fiberId = fiberId.flatten()[select]
        row = row.flatten()[select]
        xx = xx[select]
        yy = row.copy()

        # Measure the peak as CentroidLinesTask does, for consistency with the line measurements
        centroidConfig = self.config.centroidLines
        shifts = calculatePeakShifts(
            kernel,
            psf,
            xx,
            yy,
            footprintHeight=centroidConfig.footprintHeight,
            footprintWidth=centroidConfig.footprintWidth,
            centroidControl=centroidConfig.centroider.makeControl(),
            centroidPsf=makeGaussianPsf(centroidConfig.fwhm, centroidConfig.kernelSize),
            peakSearch=centroidConfig.peakSearch,
        )
        shifts.fiberId = fiberId
        shifts.row = row
        shifts.xx = xx
        shifts.yy = yy

        shifts.dxWarp = np.zeros_like(xx)
        shifts.dyWarp = np.zeros_like(xx)
        if warpDetectorMaps is not None:
            shifts.dxWarp, shifts.dyWarp = calculateWarpShifts(*warpDetectorMaps, fiberId, row)
            self.log.info(
                "Kernel peak shifts: dx = %.3f +/- %.3f, dy = %.3f +/- %.3f; adding warp shifts: "
                "dx = %.3f +/- %.3f, dy = %.3f +/- %.3f",
                np.nanmedian(shifts.dx),
                robustRms(shifts.dx[np.isfinite(shifts.dx)]),
                np.nanmedian(shifts.dy),
                robustRms(shifts.dy[np.isfinite(shifts.dy)]),
                np.nanmedian(shifts.dxWarp),
                robustRms(shifts.dxWarp[np.isfinite(shifts.dxWarp)]),
                np.nanmedian(shifts.dyWarp),
                robustRms(shifts.dyWarp[np.isfinite(shifts.dyWarp)]),
            )
            shifts.dx = shifts.dx + shifts.dxWarp
            shifts.dy = shifts.dy + shifts.dyWarp
            shifts.dxCentroid = shifts.dxCentroid + shifts.dxWarp
            shifts.dyCentroid = shifts.dyCentroid + shifts.dyWarp

        good = np.isfinite(shifts.dx) & np.isfinite(shifts.dy)
        self.log.info(
            "Measured peak shifts at %d/%d grid points: dx = %.3f +/- %.3f, dy = %.3f +/- %.3f "
            "(centroid: dx = %.3f +/- %.3f, dy = %.3f +/- %.3f)",
            good.sum(),
            len(good),
            np.median(shifts.dx[good]),
            robustRms(shifts.dx[good]),
            np.median(shifts.dy[good]),
            robustRms(shifts.dy[good]),
            np.median(shifts.dxCentroid[good]),
            robustRms(shifts.dxCentroid[good]),
            np.median(shifts.dyCentroid[good]),
            robustRms(shifts.dyCentroid[good]),
        )
        self.metadata["numGrid"] = int(good.sum())
        self.metadata["kernelSum"] = float(np.median(shifts.kernelSum[good]))
        self.metadata["dxMedian"] = float(np.median(shifts.dx[good]))
        self.metadata["dyMedian"] = float(np.median(shifts.dy[good]))
        return shifts

    def fitDistortion(self, detectorMap: DetectorMap, shifts: Struct) -> Struct:
        """Fit a polynomial distortion to the peak shifts

        The distortion is fit in detector coordinates (i.e., before the
        mapping to pixels that accounts for the chip gap in the optical arms),
        since it will be added to the optics model.

        Parameters
        ----------
        detectorMap : `pfs.drp.stella.DetectorMap`
            Mapping from fiberId,wavelength to x,y for the reference.
        shifts : `lsst.pipe.base.Struct`
            Peak shifts measured on the grid (see `measurePeakShifts`).

        Returns
        -------
        distortion : `pfs.drp.stella.PolynomialDistortion`
            Fitted distortion.
        xDetector, yDetector : `numpy.ndarray` of `float`
            Grid positions in detector coordinates.
        xResid, yResid : `numpy.ndarray` of `float`
            Residuals of the shifts from the fit.
        select : `numpy.ndarray` of `bool`
            Points used in the final fit.
        """
        detectorMap = OpticalModelDetectorMap.fromDetectorMap(detectorMap)
        detector = detectorMap.detectorModel.pixelsToDetector(shifts.xx, shifts.yy)
        xDetector = detector[:, 0]
        yDetector = detector[:, 1]

        dx = shifts.dx
        dy = shifts.dy
        good = np.isfinite(dx) & np.isfinite(dy) & np.isfinite(xDetector) & np.isfinite(yDetector)
        select = good.copy()
        numPoints = len(dx)
        errors = np.ones(numPoints, dtype=float)
        isLine = np.ones(numPoints, dtype=bool)
        bbox = Box2D(detectorMap.bbox)
        for ii in range(self.config.iterations + 1):
            distortion = PolynomialDistortion.fit(
                self.config.distortionOrder,
                bbox,
                xDetector[select],
                yDetector[select],
                dx[select],
                dy[select],
                errors[select],
                errors[select],
                isLine[select],
            )
            model = np.full((numPoints, 2), np.nan, dtype=float)
            model[good] = distortion(xDetector[good], yDetector[good])
            xResid = dx - model[:, 0]
            yResid = dy - model[:, 1]
            xRms = robustRms(xResid[select])
            yRms = robustRms(yResid[select])
            self.log.debug(
                "Distortion fit iteration %d: %d points, xRms = %.4f, yRms = %.4f",
                ii,
                select.sum(),
                xRms,
                yRms,
            )
            if ii == self.config.iterations:
                break
            with np.errstate(invalid="ignore"):
                newSelect = (
                    good
                    & (np.abs(xResid) < self.config.rejection * xRms)
                    & (np.abs(yResid) < self.config.rejection * yRms)
                )
            if np.all(newSelect == select):
                break
            select = newSelect

        self.log.info(
            "Fit order %d distortion to peak shifts with %d/%d points: xRms = %.4f, yRms = %.4f",
            self.config.distortionOrder,
            select.sum(),
            numPoints,
            xRms,
            yRms,
        )
        self.metadata["fitNumPoints"] = int(select.sum())
        self.metadata["fitXRms"] = float(xRms)
        self.metadata["fitYRms"] = float(yRms)
        return Struct(
            distortion=distortion,
            xDetector=xDetector,
            yDetector=yDetector,
            xResid=xResid,
            yResid=yResid,
            select=select,
        )

    def checkDetectorMap(
        self, oldDetectorMap: DetectorMap, newDetectorMap: DetectorMap, shifts: Struct, fit: Struct
    ) -> None:
        """Check that the new detectorMap reproduces the peak shifts

        We compare the change in position of points of fixed fiberId and
        wavelength with the measured peak shifts, and log the result. This
        checks the fit of the distortion and its application to the
        detectorMap, not the shifts themselves (see `checkTarget` for a
        comparison with the data).

        Parameters
        ----------
        oldDetectorMap : `pfs.drp.stella.DetectorMap`
            Mapping from fiberId,wavelength to x,y for the reference.
        newDetectorMap : `pfs.drp.stella.DetectorMap`
            Mapping from fiberId,wavelength to x,y for the target.
        shifts : `lsst.pipe.base.Struct`
            Peak shifts measured on the grid (see `measurePeakShifts`).
        fit : `lsst.pipe.base.Struct`
            Results of fitting the distortion (see `fitDistortion`).
        """
        select = fit.select
        fiberId = shifts.fiberId[select]
        wavelength = oldDetectorMap.findWavelength(fiberId, shifts.row[select]).astype(float)
        oldPoints = oldDetectorMap.findPoint(fiberId, wavelength)
        newPoints = newDetectorMap.findPoint(fiberId, wavelength)
        xDiff = newPoints[:, 0] - oldPoints[:, 0] - shifts.dx[select]
        yDiff = newPoints[:, 1] - oldPoints[:, 1] - shifts.dy[select]
        good = np.isfinite(xDiff) & np.isfinite(yDiff)
        xRms = robustRms(xDiff[good])
        yRms = robustRms(yDiff[good])
        self.log.info(
            "New detectorMap reproduces peak shifts to: x = %.4f +/- %.4f, y = %.4f +/- %.4f",
            np.median(xDiff[good]),
            xRms,
            np.median(yDiff[good]),
            yRms,
        )
        self.metadata["checkXRms"] = float(xRms)
        self.metadata["checkYRms"] = float(yRms)

    def adjustFiberProfiles(
        self,
        fiberProfiles: FiberProfileSet,
        kernel: afwMath.Kernel,
        oldDetectorMap: DetectorMap,
        newDetectorMap: DetectorMap,
        identity: CalibIdentity,
        visitInfo: VisitInfo,
        warpDetectorMaps: Optional[tuple[DetectorMap, DetectorMap]] = None,
    ) -> FiberProfileSet:
        """Convolve the fiber profiles with the kernel, and shift them

        Parameters
        ----------
        fiberProfiles : `pfs.drp.stella.FiberProfileSet`
            Profiles of fibers for the reference.
        kernel : `lsst.afw.math.Kernel`
            PSF-matching kernel from the reference to the target.
        oldDetectorMap : `pfs.drp.stella.DetectorMap`
            Mapping from fiberId,wavelength to x,y for the reference.
        newDetectorMap : `pfs.drp.stella.DetectorMap`
            Mapping from fiberId,wavelength to x,y for the target.
        identity : `pfs.datamodel.CalibIdentity`
            Identity of the output.
        visitInfo : `lsst.afw.image.VisitInfo`
            Visit information for the target.
        warpDetectorMaps : `tuple` of `pfs.drp.stella.DetectorMap`, optional
            Mappings from fiberId,wavelength to x,y for the reference and
            target exposures, if the target was warped onto the reference
            when measuring the kernel. The kernel doesn't include the shift of
            the warp, so the shift of the trace between these is removed from
            the shift of the trace when shifting the convolved profiles.

        Returns
        -------
        fiberProfiles : `pfs.drp.stella.FiberProfileSet`
            Profiles of fibers for the target.
        """
        metadata = fiberProfiles.metadata.deepCopy()
        setCalibHeader(metadata, "fiberProfiles", [identity.visit0], identity.toDict())
        result = FiberProfileSet.makeEmpty(identity, visitInfo, metadata)
        missing = []
        haveFiberId = set(oldDetectorMap.fiberId)
        for fiberId in fiberProfiles:
            profile = fiberProfiles[fiberId]
            if fiberId not in haveFiberId:
                missing.append(fiberId)
                result[fiberId] = profile.copy()
                continue
            rows = np.asarray(profile.rows, dtype=float)
            xOld = oldDetectorMap.getXCenter(fiberId, rows)
            xNew = newDetectorMap.getXCenter(fiberId, rows)
            if warpDetectorMaps is not None:
                # The convolved profile is displaced by the kernel's shift only, not the warp's. The
                # profile is at a fixed row, so we need the shift of the trace at fixed row (not at fixed
                # wavelength, as for the peak shifts).
                warpReference, warpTarget = warpDetectorMaps
                xNew = xNew - (warpTarget.getXCenter(fiberId, rows) - warpReference.getXCenter(fiberId, rows))
            result[fiberId] = convolveFiberProfile(
                profile, kernel, xOld, xNew, self.config.profileInterpOrder
            )
        if missing:
            self.log.warning("Fibers not in detectorMap; profiles not adjusted: %s", missing)
        return result

    def checkTarget(
        self,
        target: Exposure,
        detectorMap: DetectorMap,
        fiberProfiles: FiberProfileSet,
        pfsConfig: Optional[PfsConfig],
        arm: str,
        psf: Optional[Psf] = None,
    ) -> ArcLineSet:
        """Compare lines and traces measured on the target with the new
        detectorMap

        This is an independent check of the outputs against the data, as when
        fitting a detectorMap. We log the median of the residuals (measured
        minus model) of the lines (in x and y) and traces (in x), and their
        robust rms and "soften" value (the systematic error that, added in
        quadrature to the measurement errors, gives chi^2/dof = 1; see
        `pfs.drp.stella.fitDetectorMap.calculateFitStatistics`) about the
        median. The soften values keep the measurement noise out of the
        statistics (e.g., the per-row trace centroids on a sky exposure are
        noisy). Lines below ``targetMinSignalToNoise`` are excluded, since
        faint lines have poor (or blended) centroids.

        Parameters
        ----------
        target : `lsst.afw.image.Exposure`
            Target exposure.
        detectorMap : `pfs.drp.stella.DetectorMap`
            Mapping from fiberId,wavelength to x,y for the target.
        fiberProfiles : `pfs.drp.stella.FiberProfileSet`
            Profiles of fibers for the target.
        pfsConfig : `pfs.datamodel.PfsConfig`, optional
            Top-end configuration for the target, for selecting fibers.
        arm : `str`
            Spectrograph arm in use (``b``, ``r``, ``n``, ``m``).
        psf : `lsst.afw.detection.Psf`, optional
            PSF model for the target, for correcting the trace centroids to
            the frame of the line peaks.

        Returns
        -------
        lines : `pfs.drp.stella.ArcLineSet`
            Lines and traces measured on the target.
        """
        fiberTraces = fiberProfiles.makeFiberTracesFromDetectorMap(detectorMap)
        refLines = self.readLineList.run(detectorMap, target.getMetadata(), arm=arm)
        seed = target.visitInfo.id if target.visitInfo is not None else 0
        lines = ArcLineSet.empty()
        if len(refLines) > 0:
            lines = self.centroidLines.run(target, refLines, detectorMap, pfsConfig, fiberTraces, seed=seed)
        lines.extend(
            self.centroidTraces.run(
                target, detectorMap, pfsConfig, psf=psf, lineConfig=self.config.centroidLines
            )
        )

        isTrace = lines.description == "Trace"
        numLinesMeasured = int((~isTrace).sum())
        good = ~lines.flag & (lines.status == ReferenceLineStatus.GOOD)
        good &= np.isfinite(lines.x) & np.isfinite(lines.y)
        isLine = good & ~isTrace
        isTrace &= good
        if self.config.targetMinSignalToNoise > 0:
            with np.errstate(invalid="ignore", divide="ignore"):
                signalToNoise = lines.flux / lines.fluxErr
            isLine &= np.isfinite(signalToNoise) & (signalToNoise > self.config.targetMinSignalToNoise)

        # Model positions: traces have no wavelength, so they're measured in x only, at the measured y
        model = np.full((len(lines), 2), np.nan, dtype=float)
        model[isLine] = detectorMap.findPoint(lines.fiberId[isLine], lines.wavelength[isLine].astype(float))
        model[isTrace, 0] = detectorMap.getXCenter(lines.fiberId[isTrace], lines.y[isTrace])
        model[isTrace, 1] = lines.y[isTrace]
        isLine &= np.all(np.isfinite(model), axis=1)
        isTrace &= np.isfinite(model[:, 0])

        lineStats = self.calculateTargetStatistics(lines, model, isLine)
        traceStats = self.calculateTargetStatistics(lines, model, isTrace)
        xLineMedian, yLineMedian = lineStats.median
        xTraceMedian = traceStats.median[0]
        numLines = int(isLine.sum())
        numTrace = int(isTrace.sum())

        self.log.info(
            "Target measurements about new detectorMap: %d/%d lines: x = %.4f +/- %.4f (soften %.4f), "
            "y = %.4f +/- %.4f (soften %.4f); %d traces: x = %.4f +/- %.4f (soften %.4f)",
            numLines,
            numLinesMeasured,
            xLineMedian,
            lineStats.xRobustRms,
            lineStats.xSoften,
            yLineMedian,
            lineStats.yRobustRms,
            lineStats.ySoften,
            numTrace,
            xTraceMedian,
            traceStats.xRobustRms,
            traceStats.xSoften,
        )
        self.metadata["targetNumLines"] = numLines
        self.metadata["targetLineXMedian"] = xLineMedian
        self.metadata["targetLineXRms"] = float(lineStats.xRobustRms)
        self.metadata["targetLineXSoften"] = float(lineStats.xSoften)
        self.metadata["targetLineYMedian"] = yLineMedian
        self.metadata["targetLineYRms"] = float(lineStats.yRobustRms)
        self.metadata["targetLineYSoften"] = float(lineStats.ySoften)
        self.metadata["targetNumTrace"] = numTrace
        self.metadata["targetTraceXMedian"] = xTraceMedian
        self.metadata["targetTraceXRms"] = float(traceStats.xRobustRms)
        self.metadata["targetTraceXSoften"] = float(traceStats.xSoften)
        return lines

    def calculateTargetStatistics(self, lines: ArcLineSet, model: np.ndarray, select: np.ndarray) -> Struct:
        """Calculate statistics of the target measurements about the median

        The statistics are about the median, because the target can be
        offset as a whole (which the per-exposure adjustment of the
        detectorMap removes). Outliers are rejected iteratively, as when
        fitting a detectorMap.

        Parameters
        ----------
        lines : `pfs.drp.stella.ArcLineSet`
            Measured lines and traces.
        model : `numpy.ndarray` of `float`, shape ``(N, 2)``
            Model positions of the ``lines``.
        select : `numpy.ndarray` of `bool`
            Which of the ``lines`` to use. Traces are used only in x.

        Returns
        -------
        median : `tuple` of `float`
            Median residual (measured minus model) in x and y (pixels).
        stats : `lsst.pipe.base.Struct`
            Statistics about the median, from `calculateFitStatistics`
            (including ``xRobustRms``, ``yRobustRms``, ``xSoften`` and
            ``ySoften``), for the points that survive rejection.
        """
        isTrace = lines.description == "Trace"
        select = select.copy()
        numParameters = 2  # The median in x and y
        for ii in range(self.config.targetIterations + 1):
            xResid = lines.x[select] - model[select, 0]
            yResid = lines.y[select] - model[select, 1]
            xMedian = float(np.median(xResid)) if np.any(select) else np.nan
            useY = ~isTrace[select]
            yMedian = float(np.median(yResid[useY])) if np.any(useY) else np.nan
            median = (xMedian, yMedian)
            fit = model + np.array([[xMedian, yMedian if np.isfinite(yMedian) else 0.0]])
            stats = calculateFitStatistics(fit, lines, select, numParameters)
            if ii == self.config.targetIterations:
                break
            xSoften = stats.xRobustRms if np.isfinite(stats.xRobustRms) else 0.0
            ySoften = stats.yRobustRms if np.isfinite(stats.yRobustRms) else 0.0
            with np.errstate(invalid="ignore", divide="ignore"):
                xRatio = np.abs(stats.xResid / np.hypot(lines.xErr, xSoften))
                yRatio = np.abs(stats.yResid / np.hypot(lines.yErr, ySoften))
            keep = (xRatio < self.config.targetRejection) & (
                (yRatio < self.config.targetRejection) | isTrace
            )
            if np.all(keep[select]):
                break
            select &= keep
        stats.median = median
        return stats
