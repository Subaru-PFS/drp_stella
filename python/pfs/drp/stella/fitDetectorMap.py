import os
from collections import defaultdict, Counter
from typing import Optional, Tuple, Type

import numpy as np

import lsstDebug

from lsst.utils import getPackageDir
from lsst.pex.config import Config, Field, ListField, DictField, ConfigurableField
from lsst.pipe.base import Task, Struct
from lsst.geom import Box2D, Box2I, Extent2I, Point2D, Extent2D, AffineTransform, LinearTransform
from lsst.afw.image import VisitInfo
from lsst.daf.base import PropertyList

from pfs.datamodel.pfsTable import PfsTableWithSeparateStrings, Column
from pfs.drp.stella import DetectorMap
from pfs.drp.stella import PolynomialDistortion, MosaicPolynomialDistortion
from .DistortionContinued import Distortion
from .OpticalModel import SlitModel, OpticsModel, DetectorModel
from .OpticalModelDetectorMapContinued import OpticalModelDetectorMap
from .SplinedDetectorMapContinued import SplinedDetectorMap
from .applyExclusionZone import getExclusionZone
from .arcLine import ArcLineSet
from .fitDetectorCorrection import FitDetectorCorrectionTask, addBSplineDistortions
from .referenceLine import ReferenceLineStatus
from .utils.math import robustRms, calculateSoftening
from .table import Table


__all__ = ("FitDetectorMapConfig", "FitDetectorMapTask", "FittingError")


class LineResiduals(PfsTableWithSeparateStrings):
    """Table of residuals of line measurements

    Parameters
    ----------
    fiberId : `np.ndarray` of `int`
        Fiber identifiers.
    wavelength : `np.ndarray` of `float`
        Reference line wavelengths (nm).
    x, y : `np.ndarray` of `float`
        Differential positions relative to an external detectorMap.
    xErr, yErr : `np.ndarray` of `float`
        Errors in measured positions.
    flux : `np.ndarray` of `float`
        Measured fluxes (arbitrary units).
    fluxErr : `np.ndarray` of `float`
        Errors in measured fluxes (arbitrary units).
    flag : `np.ndarray` of `bool`
        Measurement flags (``True`` indicates an error in measurement).
    status : `np.ndarray` of `int`
        Flags whether the lines are fitted, clipped or reserved etc.
    description : `np.ndarray` of `str`
        Line descriptions (e.g., ionic species)
    xOrig, yOrig : `np.ndarray` of `float`
        Original measured positions (pixels).
    xBase, yBase : `np.ndarray` of `float`
        Expected position from base detectorMap.
    """
    schema = ArcLineSet.DamdClass.schema + [
        Column("xOrig", np.float64, "Original measured x position (pixels)", np.nan),
        Column("yOrig", np.float64, "Original measured y position (pixels)", np.nan),
        Column("xBase", np.float64, "Expected x position from base detectorMap (pixels)", np.nan),
        Column("yBase", np.float64, "Expected y position from base detectorMap (pixels)", np.nan),
    ]
    fitsExtName = "RESID"


class ArcLineResidualsSet(Table):
    """A list of `ArcLineResiduals`

    Analagous to `ArcLineSet`, this stores the position measurement of a list
    of arc lines, but the ``x,y`` positions are relative to a detectorMap. The
    original ``x,y`` positions are stored as ``xOrig,yOrig``.

    Parameters
    ----------
    data : `pandas.DataClass`
        Table data.
    """
    DamdClass = LineResiduals


def getDescriptionCounts(description, good: np.ndarray) -> str:
    """Provide a list of counts of different species

    Parameters
    ----------
    description : `np.ndarray` of `str`
        Line descriptions.
    good : `numpy.ndarray` of `bool`
        Boolean array indicating which lines are good.

    Returns
    -------
    counts : `str`
        String with counts of different species.
    """
    counts = Counter(description[good])
    return ", ".join(f"{key}: {counts[key]}" for key in sorted(counts))


def getGroupIndices(values: np.ndarray) -> dict[int, np.ndarray]:
    """Return the indices of each distinct value

    This allows operating on groups (e.g., each fiber) without the cost of
    comparing every element of the array for each group.

    Parameters
    ----------
    values : `numpy.ndarray`
        Values to group (e.g., ``fiberId``).

    Returns
    -------
    indices : `dict` mapping value to `numpy.ndarray` of `int`
        Indices of the elements with each value, in increasing order (so the
        elements are in the same order as selection by boolean mask).
    """
    order = np.argsort(values, kind="stable")
    unique, start, counts = np.unique(values[order], return_index=True, return_counts=True)
    return {
        value: order[ss:ss + nn] for value, ss, nn in zip(unique.tolist(), start.tolist(), counts.tolist())
    }


def calculateFitStatistics(
    fit: np.ndarray,
    lines: ArcLineSet,
    selection: np.ndarray,
    numParameters: int | Tuple[float, float],
    soften: Tuple[float, float] = (0.0, 0.0),
    isTrace: np.ndarray | None = None,
    **kwargs,
):
    """Calculate statistics of the distortion fit

    Parameters
    ----------
    fit : `numpy.ndarray` of `float`, shape ``(N, 2)``
        Fit positions.
    lines : `pfs.drp.stella.ArcLineSet`
        Arc line measurements.
    selection : `numpy.ndarray` of `bool`
        Flags indicating which of the ``lines`` are to be used in the
        calculation.
    numParameters : `int` or `tuple` (`float`, `float`)
        Number of parameters in fit. If a single number, the parameters are
        assumed to be shared equally between x and y; otherwise, the number
        of parameters for x and y separately.
    soften : `tuple` (`float`, `float`), optional
        Systematic error in x and y to add in quadrature to measured errors
        (pixels).
    isTrace : `numpy.ndarray` of `bool`, optional
        Which of the ``lines`` are traces. Calculated from the ``lines`` if
        not provided; providing it avoids an expensive string comparison.
    **kwargs
        Additional elements to add to results.

    Returns
    -------
    xResid, yResid : `numpy.ndarray` of `float`
        Fit residual in x,y for each of the ``lines`` (pixels).
    xRms, yRms : `float`
        Weighted RMS residual in x,y (pixels).
    xRobustRms, yRobustRms : `float`
        Robust RMS (from IQR) residual in x,y (pixels).
    chi2 : `float`
        Fit chi^2.
    dof : `float`
        Degrees of freedom.
    num : `int`
        Number of points selected.
    numParameters : `float`
        Number of parameters in fit.
    selection : `numpy.ndarray` of `bool`
        Selection used in calculating statistics.
    isTrace : `numpy.ndarray` of `bool`
        Selection of trace points, which have no reliable wavelength.
    soften : `tuple` (`float`, `float`), optional
        Systematic error in x and y that was applied to measured errors
        (pixels) in chi^2 calculation.
    xSoften, ySoften : `float`
        Calculated systematic errors required to soften errors to attain
        chi^2/dof = 1.
    """
    if isTrace is None:
        isTrace = lines.description == "Trace"
    isLine = ~isTrace

    xModel = fit[:, 0]
    yModel = fit[:, 1]

    xResid = (lines.x - xModel)
    yResid = (lines.y - yModel)

    xSelection = selection & np.isfinite(xResid)
    ySelection = xSelection & np.isfinite(yResid) & isLine
    del selection
    xNum = xSelection.sum()
    yNum = ySelection.sum()

    xRobustRms = robustRms(xResid[xSelection]) if xNum > 0 else np.nan
    yRobustRms = robustRms(yResid[ySelection]) if yNum > 0 else np.nan

    xResid2 = xResid[xSelection]**2
    yResid2 = yResid[ySelection]**2
    xErr2 = lines.xErr[xSelection]**2 + soften[0]**2
    yErr2 = lines.yErr[ySelection]**2 + soften[1]**2

    xWeight = 1.0/xErr2
    yWeight = 1.0/yErr2
    with np.errstate(invalid="ignore", divide="ignore"):
        xWeightedRms = np.sqrt(np.sum(xWeight*xResid2)/np.sum(xWeight))
        yWeightedRms = np.sqrt(np.sum(yWeight*yResid2)/np.sum(yWeight))

    chi2 = np.sum(xResid2/xErr2) + np.sum(yResid2/yErr2)

    if np.isscalar(numParameters):
        # Assume equipartition of number of parameters between dimensions
        xNumParameters = yNumParameters = numParameters/2
    else:
        xNumParameters, yNumParameters = numParameters
    numParameters = xNumParameters + yNumParameters
    num = xNum + yNum
    dof = num - numParameters
    xDof = xNum - xNumParameters
    yDof = yNum - yNumParameters
    xSoften = calculateSoftening(xResid[xSelection], lines.xErr[xSelection], xDof)
    ySoften = calculateSoftening(yResid[ySelection], lines.yErr[ySelection], yDof)

    return Struct(xResid=xResid, yResid=yResid, xRms=xWeightedRms, yRms=yWeightedRms,
                  xRobustRms=xRobustRms, yRobustRms=yRobustRms, chi2=chi2, dof=dof, num=num,
                  numParameters=numParameters, selection=xSelection, isTrace=isTrace, soften=soften,
                  xSoften=xSoften, ySoften=ySoften, **kwargs)


#: Fit statistics recorded in task metadata: metadata key suffix and the
#: function that reads it from `calculateFitStatistics` results.
FIT_STATISTICS = {
    "Chi2": lambda stats: float(stats.chi2),
    "Dof": lambda stats: int(stats.dof),
    "XRms": lambda stats: float(stats.xRms),
    "YRms": lambda stats: float(stats.yRms),
    "XRobustRms": lambda stats: float(stats.xRobustRms),
    "YRobustRms": lambda stats: float(stats.yRobustRms),
    "XSoften": lambda stats: float(stats.xSoften),
    "YSoften": lambda stats: float(stats.ySoften),
    "NumLines": lambda stats: int(stats.selection.sum()),
}


def recordFitStatistics(metadata, prefix: str, stats: Struct) -> None:
    """Record fit statistics in task metadata

    Writes one key per entry of `FIT_STATISTICS`, named ``<prefix><suffix>``
    (e.g., ``fitChi2``). Values are always written, NaN when undefined, so the
    set of keys is the same for every fit that completes. ``NumLines`` counts
    the selected lines with a finite x residual, trace points included.

    Parameters
    ----------
    metadata : `lsst.pipe.base.TaskMetadata`
        Task metadata to update.
    prefix : `str`
        Prefix for the keys.
    stats : `lsst.pipe.base.Struct`
        Fit statistics, from `calculateFitStatistics`.
    """
    for suffix, getValue in FIT_STATISTICS.items():
        metadata[prefix + suffix] = getValue(stats)


def recordFitStatisticsArrays(metadata, prefix: str, statsList: list[Struct]) -> None:
    """Record fit statistics for several subsets in task metadata

    Writes one array per entry of `FIT_STATISTICS`, named ``<prefix><suffix>``
    (e.g., ``speciesXRms``), with one element per entry of ``statsList``.

    Parameters
    ----------
    metadata : `lsst.pipe.base.TaskMetadata`
        Task metadata to update.
    prefix : `str`
        Prefix for the keys.
    statsList : `list` of `lsst.pipe.base.Struct`
        Fit statistics for each subset, from `calculateFitStatistics`.
    """
    for suffix, getValue in FIT_STATISTICS.items():
        metadata[prefix + suffix] = [getValue(stats) for stats in statsList]


class FittingError(RuntimeError):
    """Error in fitting distortion model"""
    pass


class FitDetectorMapConfig(Config):
    """Configuration for FitDetectorMapTask"""
    lineFlags = ListField(dtype=str, default=["BAD"], doc="ReferenceLineStatus flags for lines to ignore")
    traceIterations = Field(dtype=int, default=2, doc="Number of iterations for updating trace wavelengths")
    iterations = Field(dtype=int, default=3, doc="Number of rejection iterations")
    rejection = Field(dtype=float, default=4.0, doc="Rejection threshold (stdev)")
    order = Field(dtype=int, default=7, doc="Distortion order")
    reserveFraction = Field(dtype=float, default=0.1, doc="Fraction of lines to reserve in the final fit")
    soften = Field(dtype=float, default=0.01, doc="Systematic error to apply (pixels)")
    lsqThreshold = Field(dtype=float, default=1.0e-6, doc="Eigenvaluethreshold for solving least-squares")
    doSlitOffsets = Field(dtype=bool, default=False, doc="Fit for new slit offsets?")
    slitOffsetIterations = Field(dtype=int, default=2, doc="Number of iterations for measuring slit offsets")
    base = Field(dtype=str,
                 doc="Template for base detectorMap; should include '%%(arm)s' and '%%(spectrograph)s'",
                 default=os.path.join(getPackageDir("drp_pfs_data"), "detectorMap",
                                      "detectorMap-sim-%(arm)s%(spectrograph)s.fits")
                 )
    minSignalToNoise = Field(dtype=float, default=10.0,
                             doc="Minimum (flux) signal-to-noise ratio of lines to fit")
    maxCentroidError = Field(dtype=float, default=0.15, doc="Maximum centroid error (pixels) of lines to fit")
    maxRejectionFrac = Field(
        dtype=float,
        default=0.3,
        doc="Maximum fraction of lines that may be rejected in a single iteration",
    )
    minNumWavelengths = Field(dtype=int, default=3, doc="Required minimum number of discrete wavelengths")
    weightings = DictField(keytype=str, itemtype=float, default={},
                           doc="Weightings to apply to different species. Default weighting is 1.0.")
    qaNumFibers = Field(dtype=int, default=5, doc="Number of fibers to use for QA")
    exclusionRadius = Field(dtype=float, default=0,
                            doc="Exclusion radius to apply to reference lines (pixels)")
    exclusionMinRelativeIntensity = Field(
        dtype=float,
        default=0.05,
        doc="Lines fainter (median measured flux) than this fraction of another line within the exclusion "
            "radius are treated as not visible when applying the exclusion zone to that line: the faint "
            "line is excluded, but the bright line is not. Zero or negative disables this, so that all "
            "lines within the exclusion radius are excluded. As for ReadLineListConfig.",
    )
    doRejectBadLines = Field(
        dtype=bool,
        default=True,
        doc="Reject reference lines (for all fibers) whose median spectral residual departs from that of the "
            "other lines? This catches bad line list entries (e.g., misidentifications and blends).",
    )
    badLineMinNum = Field(
        dtype=int,
        default=10,
        doc="Minimum number of measurements of a reference line for it to be tested as bad",
    )
    badLineMinThreshold = Field(
        dtype=float,
        default=0.05,
        doc="Minimum threshold (pixels) for the departure of a reference line's median spectral residual "
            "from the consensus of all lines, for the line to be rejected as bad",
    )
    forced = ListField(
        dtype=bool,
        default=[],
        doc=("Array indicating which model parameters are to be forced. Length must correspond to model."
             " If empty, no parameters are forced."),
    )
    parameters = ListField(
        dtype=float,
        default=[],
        doc=("Forced parameters for fitting. Length must correspond to model. If empty, and 'forced'"
             " is set for that parameter, it defaults to zero."),
    )
    spatialOffsets = DictField(keytype=int, itemtype=float, default={}, doc="Spatial offsets to force")
    spectralOffsets = DictField(keytype=int, itemtype=float, default={}, doc="Spectral offsets to force")
    chipGap = Field(dtype=float, default=1.040/0.015, doc="Chip gap (pixels) for brm arms")
    mosaicIterations = Field(
        dtype=int,
        default=2,
        doc=(
            "Number of fitting iterations to correct for the right CCD affine transform being applied "
            "at the distorted position (only for MosaicPolynomialDistortion)"
        ),
    )
    doDetectorCorrection = Field(
        dtype=bool,
        default=False,
        doc="Fit an empirical correction for detector effects (e.g., epoxy bumps) from the traces?",
    )
    detectorCorrection = ConfigurableField(
        target=FitDetectorCorrectionTask, doc="Fit empirical correction for detector effects"
    )
    detectorCorrectionIterations = Field(
        dtype=int,
        default=1,
        doc="Number of iterations of fitting the detector correction and refitting the detectorMap",
    )
    correctionSlitOffsetIterations = Field(
        dtype=int,
        default=1,
        doc="Number of iterations for measuring slit offsets when refitting the detectorMap after applying "
        "the detector correction (starting from the previous slit offsets)",
    )


class FitDetectorMapTask(Task):
    ConfigClass = FitDetectorMapConfig
    _DefaultName = "fitDetectorMap"

    def __init__(self, *args, **kwargs):
        Task.__init__(self, *args, **kwargs)
        self.makeSubtask("detectorCorrection")
        self.debugInfo = lsstDebug.Info(__name__)

    def run(self, dataId, bbox, lines, visitInfo, metadata=None,
            spatialOffsets=None, spectralOffsets=None, base=None):
        """Fit a DistortionBasedDetectorMap to arc line measurements

        Parameters
        ----------
        dataId : `dict`
            Data identifier. Should contain at least ``arm`` (`str`; one of
            ``b``, ``r``, ``n``, ``m``) and ``spectrograph`` (`int`).
        bbox : `lsst.geom.Box2I`
            Bounding box for detector.
        lines : `pfs.drp.stella.ArcLineSet`
            Arc line measurements. The ``status`` member will be updated to
            indicate which lines were used and reserved.
        visitInfo : `lsst.afw.image.VisitInfo`
            Visit information for exposure.
        metadata : `lsst.daf.base.PropertyList`, optional
            DetectorMap metadata (FITS header).
        spatialOffsets, spectralOffsets : `numpy.ndarray` of `float`
            Spatial and spectral offsets to use, if ``doSlitOffsets=False``,
            in the directions of increasing x and y (as from
            `pfs.drp.stella.getPhysicalSlitOffsets`).
        base : `pfs.drp.stella.SplinedDetectorMap`, optional
            Base detectorMap. If not provided, one pointed to in the config will
            be read in.

        Returns
        -------
        detectorMap : `pfs.drp.stella.DetectorMap`
            Mapping of fiberId,wavelength to x,y.
        xResid, yResid : `numpy.ndarray` of `float`
            Fit residual in x,y for each of the ``lines`` (pixels).
        xRms, yRms : `float`
            Weighted RMS residual in x,y (pixels).
        xRobustRms, yRobustRms : `float`
            Robust RMS (from IQR) residual in x,y (pixels).
        chi2 : `float`
            Fit chi^2.
        dof : `float`
            Degrees of freedom.
        num : `int`
            Number of points selected.
        numParameters : `float`
            Number of parameters in fit.
        selection : `numpy.ndarray` of `bool`
            Selection used in calculating statistics.
        soften : `tuple` (`float`, `float`), optional
            Systematic error in x and y that was applied to measured errors
            (pixels) in chi^2 calculation.
        xSoften, ySoften : `float`
            Calculated systematic errors required to soften errors to attain
            chi^2/dof = 1.
        reserved : `numpy.ndarray` of `bool`
            Array indicating which lines were reserved from the fit.

        Raises
        ------
        FittingError
            If the data is not of sufficient quality to fit.
        """
        if base is None:
            base = self.getBaseDetectorMap(dataId)
        else:
            base = OpticalModelDetectorMap.fromDetectorMap(base)
        if self.config.doSlitOffsets:
            base.setSlitOffsets(np.zeros(len(base)), np.zeros(len(base)))
        else:
            self.copySlitOffsets(base, spatialOffsets, spectralOffsets)
        dispersion = base.getDispersionAtCenter(base.fiberId[len(base)//2])
        DistortionClass = self.getDistortionClass(dataId["arm"])
        if self.config.doSlitOffsets:
            self.initializeSlitOffsets(base, lines, dispersion)
        if self.config.doDetectorCorrection:
            # Fit the detector correction afresh, rather than on top of any existing correction
            base = self.setDetectorDistortions(base, [])
        numCorrectionIterations = (
            self.config.detectorCorrectionIterations if self.config.doDetectorCorrection else 0
        )
        correction = None
        # Draw the reserved lines once, so that every fit (trace and correction iterations) reserves the same
        # lines, and the reserved lines are never used in any of the fits.
        reserved = self.selectReserved(self.getGoodLines(lines, dispersion), visitInfo.id)
        for correctionIteration in range(numCorrectionIterations + 1):
            for ii in range(self.config.traceIterations or 1):
                self.log.debug("Commencing trace iteration %d", ii)
                residuals = self.calculateBaseResiduals(base, lines)

                weights = self.calculateWeights(lines)
                results = self.fitDistortion(
                    base.bbox,
                    residuals,
                    weights,
                    dispersion,
                    seed=visitInfo.id,
                    DistortionClass=DistortionClass,
                    reserved=reserved,
                )
                reserved = results.reserved
                detectorMap = self.makeDetectorMap(base, bbox, results.distortion, visitInfo, metadata)
                numParameters = results.numParameters
                if self.config.doSlitOffsets:
                    numSlitOffsetIterations = (
                        self.config.slitOffsetIterations
                        if correctionIteration == 0
                        else self.config.correctionSlitOffsetIterations
                    )
                    for _ in range(numSlitOffsetIterations):
                        offsets = self.measureSlitOffsets(detectorMap, lines, results.selection, weights)
                    numParameters += offsets.numParameters
                if not self.updateTraceWavelengths(lines, detectorMap):
                    break

            if correctionIteration == numCorrectionIterations:
                break
            # The correction is fit to all good traces that weren't reserved, not just those that survived
            # the outlier rejection: the rejection was against a model without the correction, so it
            # preferentially removes the traces that the correction is meant to fix.
            # FitDetectorCorrectionTask has its own protection against outliers (maxResidual).
            correctionSelection = self.getGoodLines(lines, dispersion) & ~reserved
            increment = self.fitDetectorCorrection(lines, detectorMap, correctionSelection)
            if increment is None:
                break
            correction = addBSplineDistortions(correction, increment)
            base = self.setDetectorDistortions(base, [correction])
            if self.config.doSlitOffsets:
                # Start from the slit offsets we've measured, so that the outlier rejection in the next fit
                # isn't dominated by the slit offsets, and the slit offsets need less refinement.
                base.setSlitOffsets(detectorMap.getSpatialOffsets(), detectorMap.getSpectralOffsets())

        if correction is not None:
            # The detector correction applies only to x. It is regularized, so this overestimates the
            # effective number of parameters.
            numParameters = (numParameters/2 + correction.getNumParameters(), numParameters/2)
        results = self.measureQuality(lines, detectorMap, results.selection, numParameters)
        results.detectorMap = detectorMap
        results.reserved = reserved

        lines.status[results.selection] |= ReferenceLineStatus.DETECTORMAP_USED
        lines.status[results.reserved] |= ReferenceLineStatus.DETECTORMAP_RESERVED

        if self.debugInfo.finalResiduals:
            self.plotResiduals(residuals, results.xResid, results.yResid, results.selection, results.reserved,
                               dispersion)

        if self.debugInfo.lineQa:
            self.lineQa(lines, detectorMap)
        if self.debugInfo.wlResid:
            self.plotWavelengthResiduals(detectorMap, lines, results.selection, results.reserved)
        return results

    def getBaseDetectorMap(self, dataId):
        """Provide the detectorMap on which this will be based

        We retrieve the detectorMap by filename (through the config). This
        might be upgraded later to use the butler.

        Parameters
        ----------
        dataId : `dict`
            Data identifier. Should include ``arm`` (`str`) and ``spectrograph``
            (`int`) in order to allow selection of different detectorMaps for
            different gratings.

        Returns
        -------
        detectorMap : `pfs.drp.stella.OpticalModelDetectorMap`
            Base detectorMap.
        """
        filename = self.config.base % dataId
        jeg = DetectorMap.readFits(filename)  # JEG model

        if dataId["arm"] in "brm":
            # Add in the chip gap that was removed by the simulator
            chipGap = self.config.chipGap  # pixels
            xCenter = jeg.getXCenter(jeg.fiberId, np.full(len(jeg), jeg.getBBox().getCenterY()))
            select = xCenter > jeg.getBBox().getCenterX()

            # Grow the bounding box to include the chip gap
            if not isinstance(jeg, SplinedDetectorMap):
                raise RuntimeError("Base detectorMap must be a SplinedDetectorMap")
            box = jeg.getBBox()
            newBox = Box2I(box.getMin(), box.getMax() + Extent2I(int(np.ceil(chipGap)), 0))
            jeg = SplinedDetectorMap(
                newBox,
                jeg.fiberId,
                [jeg.getXCenterSpline(ff).getX() for ff in jeg.fiberId],
                [jeg.getXCenterSpline(ff).getY() + (chipGap if select[ii] else 0.0)
                 for ii, ff in enumerate(jeg.fiberId)],
                [jeg.getWavelengthSpline(ff).getX() for ff in jeg.fiberId],
                [jeg.getWavelengthSpline(ff).getY() for ff in jeg.fiberId],
                jeg.getSpatialOffsets(),
                jeg.getSpectralOffsets(),
                jeg.getVisitInfo(),
                jeg.getMetadata(),
            )

        slit = SlitModel(jeg)
        optics = OpticsModel(jeg)
        detector = DetectorModel(jeg.getBBox())
        return OpticalModelDetectorMap(slit, optics, detector, jeg.getVisitInfo(), jeg.getMetadata())

    def fitDetectorCorrection(
        self, lines: ArcLineSet, detectorMap: OpticalModelDetectorMap, selection: np.ndarray
    ) -> Optional[Distortion]:
        """Fit an (incremental) empirical correction for detector effects

        The correction is fit to the residuals in x of the selected trace
        measurements.

        Parameters
        ----------
        lines : `pfs.drp.stella.ArcLineSet`
            Line measurements.
        detectorMap : `pfs.drp.stella.OpticalModelDetectorMap`
            Current detectorMap.
        selection : `numpy.ndarray` of `bool`
            Which measurements to use.

        Returns
        -------
        correction : `pfs.drp.stella.BSplineDistortion` or `None`
            Correction to add to the current correction, or `None` if there are
            no trace measurements.
        """
        isTrace = selection & (lines.description == "Trace")
        if not np.any(isTrace):
            self.log.warning("No trace measurements with which to fit the detector correction")
            return None
        fiberId = lines.fiberId[isTrace]
        xx = lines.x[isTrace].astype(float)
        yy = lines.y[isTrace].astype(float)
        dx = xx - detectorMap.getXCenter(fiberId, yy)
        correction = self.detectorCorrection.run(
            detectorMap.bbox, detectorMap.detectorModel.getIsDivided(), fiberId, xx, yy, dx
        )
        values = correction(xx, yy)[:, 0]
        self.log.info(
            "Fit detector correction from %d traces: rms %f, max %f pixels",
            isTrace.sum(), np.sqrt(np.mean(values**2)), np.max(np.abs(values)),
        )
        return correction

    def setDetectorDistortions(
        self, detectorMap: OpticalModelDetectorMap, distortions: list[Distortion]
    ) -> OpticalModelDetectorMap:
        """Return a copy of the detectorMap with different detector distortions

        Parameters
        ----------
        detectorMap : `pfs.drp.stella.OpticalModelDetectorMap`
            DetectorMap to copy.
        distortions : `list` of `pfs.drp.stella.Distortion`
            Distortions to apply in the detector model.

        Returns
        -------
        detectorMap : `pfs.drp.stella.OpticalModelDetectorMap`
            Copy of the detectorMap, with the new detector distortions.
        """
        model = detectorMap.detectorModel
        if model.getIsDivided():
            detector = DetectorModel(model.getBBox(), model.getRightCcd(), distortions)
        else:
            detector = DetectorModel(model.getBBox(), distortions)
        return OpticalModelDetectorMap(
            detectorMap.slitModel.copy(),
            detectorMap.opticsModel.copy(),
            detector,
            detectorMap.visitInfo,
            detectorMap.metadata,
        )

    def removeDetectorDistortions(
        self, base: DetectorMap, xx: np.ndarray, yy: np.ndarray
    ) -> tuple[DetectorMap, np.ndarray, np.ndarray]:
        """Remove the base's detector distortions from measured positions

        The detector distortions (e.g., the detector correction) are in the
        pixel frame: they move light from where the rest of the model puts it
        to where it lands on the detector, so they must be evaluated at the
        measured positions. Until the distortion has been fit, the base model
        positions can be tens of pixels from the measured positions, so
        evaluating the detector distortions there (as the base model would)
        puts them in the wrong place. Instead, we remove the detector
        distortions from the measured positions, as the final detectorMap
        will, and return a base without them.

        Parameters
        ----------
        base : `pfs.drp.stella.DetectorMap`
            Base detectorMap.
        xx, yy : `numpy.ndarray` of `float`
            Measured positions (pixels).

        Returns
        -------
        base : `pfs.drp.stella.DetectorMap`
            Base detectorMap without detector distortions.
        xx, yy : `numpy.ndarray` of `float`
            Measured positions with the detector distortions removed (pixels).
        """
        if not isinstance(base, OpticalModelDetectorMap):
            return base, xx, yy
        distortions = base.detectorModel.getDistortions()
        if not distortions:
            return base, xx, yy

        def calculateDistortion(xPos: np.ndarray, yPos: np.ndarray) -> np.ndarray:
            """Sum of the detector distortions at the given positions"""
            total = np.zeros((xPos.size, 2), dtype=float)
            finite = np.isfinite(xPos) & np.isfinite(yPos)
            for dd in distortions:
                total[finite] += dd(xPos[finite], yPos[finite])
            return total

        # Solve undistorted + distortion(undistorted) = measured by fixed-point iteration; the distortions
        # are small and smooth, so this converges very quickly.
        measured = np.stack([xx, yy], axis=1)
        undistorted = measured
        for _ in range(3):
            undistorted = measured - calculateDistortion(undistorted[:, 0], undistorted[:, 1])
        return self.setDetectorDistortions(base, []), undistorted[:, 0], undistorted[:, 1]

    def getDistortionClass(self, arm: str) -> Type:
        """Return the class to use for the distortion

        Parameters
        ----------
        arm : `str`
            Spectrograph arm in use (one of ``b``, ``r``, ``n``, ``m``).

        Returns
        -------
        distortionClass : `type`
            Class to use for the distortion.
        """
        return PolynomialDistortion if arm == "n" else MosaicPolynomialDistortion

    def makeDetectorMap(
        self,
        base: OpticalModelDetectorMap,
        bbox: Box2I,
        distortion: Distortion,
        visitInfo: VisitInfo,
        metadata: PropertyList,
    ) -> DetectorMap:
        """Make a DetectorMap from a base and distortion

        The detector distortions (e.g., the detector correction) of the base are
        carried over to the new detectorMap.

        Parameters
        ----------
        base : `pfs.drp.stella.OpticalModelDetectorMap`
            Base detectorMap.
        distortion : `pfs.drp.stella.Distortion`
            Distortion to apply.
        visitInfo : `lsst.afw.image.VisitInfo`
            Visit information for exposure.
        metadata : `lsst.daf.base.PropertyList`
            DetectorMap metadata (FITS header).

        Returns
        -------
        detectorMap : `pfs.drp.stella.OpticalModelDetectorMap`
            DetectorMap with distortion applied.
        """
        slit = base.slitModel.copy()
        # Detector distortions (e.g., the detector correction) are carried over from the base
        detectorDistortions = [dd.clone() for dd in base.detectorModel.getDistortions()]
        if isinstance(distortion, MosaicPolynomialDistortion):
            # The MosaicPolynomialDistortion evaluates its affine transform
            # on positions normalized by the distortion range (the base
            # bbox, which includes the chip gap), but the DetectorModel
            # normalizes by the detector bbox. Re-express the affine
            # transform in the DetectorModel's normalization.
            fitRange = distortion.getRange()
            fitOffset = Point2D(fitRange.getCenterX(), fitRange.getCenterY())
            fitScale = Extent2D(2.0/fitRange.getWidth(), 2.0/fitRange.getHeight())
            detOffset = Point2D(0.5*(bbox.getMinX() + bbox.getMaxX()), 0.5*(bbox.getMinY() + bbox.getMaxY()))
            detScale = Extent2D(2.0/(bbox.getMaxX() - bbox.getMinX()), 2.0/(bbox.getMaxY() - bbox.getMinY()))
            # Transform from DetectorModel normalization to fit normalization
            renormalize = AffineTransform(
                LinearTransform.makeScaling(
                    fitScale.getX()/detScale.getX(), fitScale.getY()/detScale.getY()
                ),
                Extent2D(
                    fitScale.getX()*(detOffset.getX() - fitOffset.getX()),
                    fitScale.getY()*(detOffset.getY() - fitOffset.getY()),
                ),
            )
            rightCcd = distortion.getAffine()*renormalize
            distortion = PolynomialDistortion(
                distortion.getOrder(),
                distortion.getRange(),
                distortion.getXCoefficients(),
                distortion.getYCoefficients(),
            )
            detector = DetectorModel(bbox, rightCcd, detectorDistortions)
        elif isinstance(distortion, PolynomialDistortion):
            detector = DetectorModel(bbox, detectorDistortions)
        else:
            raise RuntimeError(f"Unknown distortion type: {distortion}")
        optics = OpticsModel(
            base.opticsModel.getSpatial(), base.opticsModel.getSpectral(),
            base.opticsModel.getX(), base.opticsModel.getY(),
            [distortion],
        )

        return OpticalModelDetectorMap(slit, optics, detector, visitInfo, metadata)

    def getGoodLines(self, lines: ArcLineSet, dispersion: Optional[float] = None) -> np.ndarray:
        """Return a boolean array indicating which lines are good.

        Parameters
        ----------
        lines : `ArcLineSet`
            Line measurements.
        dispersion : `float`, optional
            Dispersion (nm/pixel) to use for applying exclusion zone.

        Returns
        -------
        good : `numpy.ndarray` of `bool`
            Boolean array indicating which lines are good.
        """
        def getCounts():
            """Provide a list of counts of different species"""
            if self.log.isEnabledFor(self.log.DEBUG):
                return getDescriptionCounts(lines.description, good)
            return ""

        isTrace = lines.description == "Trace"
        self.log.debug("%d lines in list", len(lines))
        good = lines.flag == 0
        self.log.debug("%d good lines after measurement flags (%s)", good.sum(), getCounts())
        good &= (lines.status & ReferenceLineStatus.fromNames(*self.config.lineFlags)) == 0
        self.log.debug("%d good lines after line status (%s)", good.sum(), getCounts())
        good &= np.isfinite(lines.x) & np.isfinite(lines.y)
        good &= np.isfinite(lines.xErr) & np.isfinite(lines.yErr)
        self.log.debug("%d good lines after finite positions (%s)", good.sum(), getCounts())
        if self.config.minSignalToNoise > 0:
            good &= np.isfinite(lines.flux) & np.isfinite(lines.fluxErr)
            self.log.debug("%d good lines after finite intensities (%s)", good.sum(), getCounts())
            with np.errstate(invalid="ignore", divide="ignore"):
                good &= (lines.flux/lines.fluxErr) > self.config.minSignalToNoise
            self.log.debug("%d good lines after signal-to-noise (%s)", good.sum(), getCounts())
        if self.config.maxCentroidError > 0:
            maxCentroidError = self.config.maxCentroidError
            good &= (lines.xErr > 0) & (lines.xErr < maxCentroidError)
            good &= ((lines.yErr > 0) & (lines.yErr < maxCentroidError)) | isTrace
            self.log.debug("%d good lines after centroid errors (%s)", good.sum(), getCounts())
        if dispersion is not None and self.config.exclusionRadius > 0 and not np.all(isTrace):
            isLine = ~isTrace
            lineWavelength = lines.wavelength[isLine]
            groups = getGroupIndices(lineWavelength)
            wavelength = np.array(sorted(groups.keys()), dtype=float)
            lineStatus = lines.status[isLine]
            status = [np.bitwise_or.reduce(lineStatus[groups[wl]]) for wl in wavelength]
            # The measured fluxes stand in for the intensities of the line list, which aren't available
            intensity = None
            if self.config.exclusionMinRelativeIntensity > 0:
                flux = lines.flux[isLine]
                measured = (lines.flag[isLine] == 0) & np.isfinite(flux)
                intensity = np.full(len(wavelength), np.nan)
                for ii, wl in enumerate(wavelength):
                    indices = groups[wl]
                    indices = indices[measured[indices]]
                    if indices.size > 0:
                        intensity[ii] = np.median(flux[indices])
            exclusionRadius = dispersion*self.config.exclusionRadius
            exclude = getExclusionZone(
                wavelength,
                exclusionRadius,
                np.array(status),
                intensity,
                self.config.exclusionMinRelativeIntensity,
            )
            good &= np.isin(lines.wavelength, wavelength[exclude], invert=True) | isTrace
            self.log.debug("%d good lines after %.2f nm exclusion zone (%s)",
                           good.sum(), exclusionRadius, getCounts())
        return good

    def calculateSlitPositions(
        self,
        detectorMap: DetectorMap,
        lines: ArcLineSet,
    ) -> Struct:
        """Calculate the positions in the preslit frame for each measurement

        The "preslit" frame is the slit frame before applying the slit offsets,
        in units of pixels. It is useful for measuring the slit offsets and any
        distortion in the slit frame.

        Parameters
        ----------
        detectorMap : `pfs.drp.stella.DetectorMap`
            DetectorMap to use for calculating residuals.
        lines : `ArcLineSet`
            Arc line measurements.

        Returns
        -------
        xiModel, etaModel : `numpy.ndarray` of `float`
            Expected position in the preslit frame (pixels).
        xiMeas, etaMeas : `numpy.ndarray` of `float`
            Measured position in the preslit frame (pixels).
        """
        numLines = len(lines)
        xiModel = np.full(numLines, np.nan, dtype=float)
        etaModel = np.full(numLines, np.nan, dtype=float)
        xiMeas = np.full(numLines, np.nan, dtype=float)
        etaMeas = np.full(numLines, np.nan, dtype=float)

        isTrace = lines.description == "Trace"
        isLine = ~isTrace

        # We don't apply any slit distortions, since we're going to fit those.
        # This prevents us from applying distortion on top of distortions
        # It also ensures that the fiberPitch is positive, which is important for fitting the distortions.
        dummy = OpticalModelDetectorMap(
            detectorMap.slitModel.withoutDistortion(),
            detectorMap.opticsModel.copy(),
            detectorMap.detectorModel.copy(),
        )

        if np.any(isLine):
            modelSlit = dummy.slitModel.spectrographToPreSlit(
                lines.fiberId[isLine], lines.wavelength[isLine]
            )
            measSlit = dummy.slitModel.slitToPreSlit(
                dummy.opticsModel.detectorToSlit(
                    dummy.detectorModel.pixelsToDetector(lines.x[isLine], lines.y[isLine])
                )
            )

            xiMeas[isLine] = measSlit[:, 0]
            etaMeas[isLine] = measSlit[:, 1]
            xiModel[isLine] = modelSlit[:, 0]
            etaModel[isLine] = modelSlit[:, 1]

        if np.any(isTrace):
            # We need to calculate the position of the trace in pre-slit coordinates
            # but we don't have a wavelength for it. We have splines for each fiber
            # that we can use to calculate the model pre-slit x position.
            for ff in np.unique(lines.fiberId[isTrace]):
                select = (lines.fiberId == ff) & isTrace
                if not np.any(select):
                    continue
                xiSpline = dummy.getSpline(
                    ff,
                    OpticalModelDetectorMap.Coordinate.DETECTOR_Y,
                    OpticalModelDetectorMap.Coordinate.PRESLIT_XI,
                )
                etaSpline = dummy.getSpline(
                    ff,
                    OpticalModelDetectorMap.Coordinate.DETECTOR_Y,
                    OpticalModelDetectorMap.Coordinate.PRESLIT_ETA,
                )
                measSlit = dummy.slitModel.slitToPreSlit(
                    dummy.opticsModel.detectorToSlit(
                        dummy.detectorModel.pixelsToDetector(lines.x[select], lines.y[select])
                    )
                )

                xiModel[select] = xiSpline(lines.y[select].astype(float))
                etaModel[select] = etaSpline(lines.y[select].astype(float))
                xiMeas[select] = measSlit[:, 0]
                etaMeas[select] = measSlit[:, 1]

        return Struct(xiModel=xiModel, etaModel=etaModel, xiMeas=xiMeas, etaMeas=etaMeas)

    def initializeSlitOffsets(
        self,
        detectorMap: DetectorMap,
        lines: ArcLineSet,
        dispersion: float,
    ) -> None:
        """Initialize slit offsets for base detectorMap

        We initialize the slit offsets for all fibers to the median of the
        residuals. This allows a better fit in the spectral dimension, although
        it doesn't seem to help with the spatial dimension.

        The detectorMap is modified in-place.

        Parameters
        ----------
        detectorMap : `pfs.drp.stella.DetectorMap`
            Base detectorMap.
        lines : `ArcLineSet`
            Original line measurements (NOT the residuals).
        dispersion : `float`
            Dispersion (nm/pixel) to use for applying exclusion zone.
        """
        numFibers = len(detectorMap)
        select = self.getGoodLines(lines, dispersion)
        select &= lines.description != "Trace"

        positions = self.calculateSlitPositions(detectorMap, lines[select])
        spectralResidual = positions.etaMeas - positions.etaModel

        spatial = 0.0  # This works better than the median spatial residual
        spectral = np.median(spectralResidual)

        self.log.info("Initializing slit offsets to spatial=%.3f, spectral=%.3f", spatial, spectral)
        detectorMap.setSlitOffsets(
            np.full(numFibers, spatial, dtype=float), np.full(numFibers, spectral, dtype=float)
        )

        # Set forced offsets
        if set(self.config.spatialOffsets.keys()) != set(self.config.spectralOffsets.keys()):
            raise RuntimeError("Must specify spatial and spectral offsets for the same fibers")
        for ff in set(self.config.spatialOffsets.keys()).intersection(set(detectorMap.fiberId)):
            detectorMap.setSlitOffsets(ff, self.config.spatialOffsets[ff], self.config.spectralOffsets[ff])

    def measureSlitOffsets(self, detectorMap, lines, select, weights):
        """Measure slit offsets for base detectorMap

        The detectorMap is modified in-place.

        Parameters
        ----------
        detectorMap : `pfs.drp.stella.DetectorMap`
            Base detectorMap.
        lines : `ArcLineSet`
            Original line measurements (NOT the residuals).
        select : `numpy.ndarray` of `bool`
            Boolean array indicating which lines to use.
        weights : `numpy.ndarray` of `float`
            Weights for each line. This excludes the weighting that comes from
            the measurement errors, and should be the square root of the usual
            weighting applied to the Fisher matrix.

        Returns
        -------
        xResid, yResid : `numpy.ndarray` of `float`
            Fit residual in x,y for each of the ``lines`` (pixels).
        xRms, yRms : `float`
            Weighted RMS residual in x,y (pixels).
        xRobustRms, yRobustRms : `float`
            Robust RMS (from IQR) residual in x,y (pixels).
        chi2 : `float`
            Fit chi^2.
        dof : `float`
            Degrees of freedom.
        soften : `tuple` (`float`, `float`), optional
            Systematic error in x and y that was applied to measured errors
            (pixels).
        """
        sysErr = self.config.soften
        numFibers = len(detectorMap)
        fiberId = lines.fiberId
        isTrace = lines.description == "Trace"
        notTrace = ~isTrace

        # Predicted pixel positions
        model = np.full((len(lines), 2), np.nan, dtype=float)
        model[notTrace] = detectorMap.findPoint(lines.fiberId[notTrace], lines.wavelength[notTrace])
        model[isTrace, 0] = detectorMap.getXCenter(lines.fiberId[isTrace], lines.y[isTrace])

        # Calculate scale of slit offsets in the slit coordinates, for converting measurements to slit offsets
        offsetDetectorMap = detectorMap.clone()
        offsetDetectorMap.applySlitOffset(1.0, 0.0)
        xModelOffset = np.full((len(lines), 2), np.nan, dtype=float)
        xModelOffset[notTrace] = offsetDetectorMap.findPoint(
            lines.fiberId[notTrace], lines.wavelength[notTrace]
        )
        # Traces are modeled at their measured row, rather than at their (approximate) wavelength
        xModelOffset[isTrace, 0] = offsetDetectorMap.getXCenter(lines.fiberId[isTrace], lines.y[isTrace])
        offsetDetectorMap = detectorMap.clone()
        offsetDetectorMap.applySlitOffset(0.0, 1.0)
        # Traces have no spectral model (it's NaN), so their spectral scale is irrelevant
        yModelOffset = np.full((len(lines), 2), np.nan, dtype=float)
        yModelOffset[notTrace] = offsetDetectorMap.findPoint(
            lines.fiberId[notTrace], lines.wavelength[notTrace]
        )

        # spatialScale,spectralScale are in units of pixels per slit offset
        spatialScale = xModelOffset[:, 0] - model[:, 0]
        spectralScale = yModelOffset[:, 1] - model[:, 1]

        # Slit offset residuals
        dx = (lines.x - model[:, 0])/spatialScale
        dy = (lines.y - model[:, 1])/spectralScale
        xErr = np.hypot(lines.xErr, sysErr)/spatialScale
        yErr = np.hypot(lines.yErr, sysErr)/spectralScale

        fit = np.full((len(lines), 2), np.nan, dtype=float)

        def getUsable(subset: np.ndarray | slice) -> np.ndarray:
            """Return which measurements are usable

            Traces have no spectral position, so we only require the spatial
            measurement for them.
            """
            spatialOk = np.isfinite(dx[subset]) & np.isfinite(xErr[subset])
            spectralOk = np.isfinite(dy[subset]) & np.isfinite(yErr[subset])
            return spatialOk & (spectralOk | isTrace[subset])

        use = select & getUsable(slice(None))

        spatial = np.zeros(numFibers, dtype=float)
        spectral = np.zeros(numFibers, dtype=float)

        # Indices for each fiber; much faster than using a boolean mask over all lines for each fiber
        fiberIndices = getGroupIndices(fiberId)

        noMeasurements = set()
        for ii, ff in enumerate(detectorMap.getFiberId()):
            haveSpatial = ff in self.config.spatialOffsets
            haveSpectral = ff in self.config.spectralOffsets
            if haveSpatial != haveSpectral:
                raise RuntimeError(f"Must specify both spatial and spectral offsets for fiberId={ff}")
            if haveSpatial:
                # Nothing else to do. The slit offsets have already been applied in initializeSlitOffsets;
                # this method is merely refining the offsets, and the forced offsets shouldn't be refined.
                continue

            thisFiber = fiberIndices.get(int(ff))  # indices of this fiber's measurements
            if thisFiber is None:
                self.log.debug("No measurements for fiberId=%d", ff)
                noMeasurements.add(ff)
                continue

            # If all lines were rejected in previous fits, restore all lines, just for this. Traces are left
            # alone: they don't constrain the spectral offset.
            if not np.any(use[thisFiber] & notTrace[thisFiber]):
                restore = thisFiber[notTrace[thisFiber]]
                use[restore] = getUsable(restore)

            choose = thisFiber[use[thisFiber]]  # indices of this fiber's measurements to use
            numChoose = choose.size

            chooseFiber = np.ones(numChoose, dtype=bool)
            notTraceFiber = notTrace[choose]
            linesFiber = lines[choose]
            modelFiber = model[choose]
            fitFiber = fit[choose]
            dxFiber = dx[choose]
            dyFiber = dy[choose]
            xErrFiber = xErr[choose]
            yErrFiber = yErr[choose]
            weightsFiber = weights[choose]
            spatialScaleFiber = spatialScale[choose]
            spectralScaleFiber = spectralScale[choose]

            for jj in range(self.config.iterations):
                if not np.any(chooseFiber):
                    break

                yChoose = chooseFiber & notTraceFiber

                # Robust measurement
                spatialFiber = np.median(dxFiber[chooseFiber])
                if np.any(yChoose):
                    spectralFiber = np.median(dyFiber[yChoose])
                else:
                    spectralFiber = 0.0

                fitFiber[:, 0] = modelFiber[:, 0] + spatialFiber*spatialScaleFiber
                fitFiber[:, 1] = modelFiber[:, 1] + spectralFiber*spectralScaleFiber

                result = calculateFitStatistics(fitFiber, linesFiber, chooseFiber, 2, isTrace=~notTraceFiber)
                newChooseFiber = chooseFiber & self.rejectOutliers(result, linesFiber.xErr, linesFiber.yErr)

                if np.all(newChooseFiber == chooseFiber):
                    # Converged
                    break
                chooseFiber = newChooseFiber

            # Final fit, with more precise measurement
            if not np.any(chooseFiber):
                noMeasurements.add(ff)
                continue
            yChoose = chooseFiber & notTraceFiber
            with np.errstate(divide="ignore"):
                spatialFiber = np.average(
                    dxFiber[chooseFiber], weights=(weightsFiber[chooseFiber]/xErrFiber[chooseFiber])**2
                )
                if np.any(yChoose):
                    spectralFiber = np.average(
                        dyFiber[yChoose], weights=(weightsFiber[yChoose]/yErrFiber[yChoose])**2
                    )
                else:
                    spectralFiber = 0.0

            fit[choose, 0] = model[choose, 0] + spatialFiber*spatialScale[choose]
            fit[choose, 1] = model[choose, 1] + spectralFiber*spectralScale[choose]

            use[choose] = chooseFiber
            spatial[ii] = spatialFiber
            spectral[ii] = spectralFiber

        if noMeasurements:
            self.log.info("Unable to measure slit offsets for %d fiberIds: %s",
                          len(noMeasurements), sorted(map(int, noMeasurements)))
            badFibers = np.isin(detectorMap.fiberId, np.array(list(noMeasurements)))
            goodFibers = ~badFibers
            spatial[badFibers] = np.mean(spatial[goodFibers])
            spectral[badFibers] = np.mean(spectral[goodFibers])

            for ff, spatialFiber, spectralFiber in zip(
                detectorMap.fiberId[badFibers], spatial[badFibers], spectral[badFibers]
            ):
                choose = fiberIndices.get(int(ff))
                if choose is None:
                    continue
                fit[choose, 0] = model[choose, 0] + spatialFiber*spatialScale[choose]
                fit[choose, 1] = model[choose, 1] + spectralFiber*spectralScale[choose]

        result = calculateFitStatistics(
            fit, lines, use, 2*(numFibers - len(noMeasurements)), isTrace=isTrace
        )
        self.log.info(
            "Slit offsets measurement: chi2=%f dof=%d xRMS=%f yRMS=%f xSoften=%f ySoften=%f "
            "from %d/%d lines (%s)",
            result.chi2, result.dof, result.xRms, result.yRms, result.xSoften, result.ySoften,
            use.sum(), select.sum(), getDescriptionCounts(lines.description, use)
        )

        self.log.debug("Median slit offset changes: %f,%f", np.median(spatial), np.median(spectral))
        spatial += detectorMap.getSpatialOffsets()
        spectral += detectorMap.getSpectralOffsets()
        self.log.debug("Spatial offsets: %s", spatial)
        self.log.debug("Spectral offsets: %s", spectral)

        detectorMap.setSlitOffsets(spatial, spectral)

        if self.debugInfo.slitOffsets:
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(ncols=2)
            axes[0].plot(detectorMap.fiberId, spatial, "ko")
            axes[0].set_xlabel("fiberId")
            axes[0].set_ylabel("Spatial offset (pixels)")
            axes[0].set_title("Spatial offsets")
            axes[1].plot(detectorMap.fiberId, spectral, "ko")
            axes[1].set_xlabel("fiberId")
            axes[1].set_ylabel("Spectral offset (pixels)")
            axes[1].set_title("Spectral offsets")
            plt.show()

        return result

    def updateTraceWavelengths(self, lines: ArcLineSet, detectorMap: DetectorMap) -> bool:
        """Update trace wavelengths

        Trace wavelengths are approximate only, and based on the original
        detectorMap (which we are correcting). If there is a big shift, the
        inaccuracy of the trace wavelengths can adversely affect the quality of
        the fit. We therefore update the trace wavelengths with the new
        detectorMap and re-fit.

        Parameters
        ----------
        lines : `ArcLineSet`
            Measured line positions. May also include traces, the wavelengths of
            which will be updated in-place.
        detectorMap : `DetectorMap`
            Best current estimate of the mapping between fiberId,wavelength and
            x,y.

        Returns
        -------
        anyTrace : `bool`
            Any traces got updated?
        """
        isTrace = lines.description == "Trace"
        if not np.any(isTrace):
            return False
        lines.wavelength[isTrace] = detectorMap.findWavelength(lines.fiberId[isTrace], lines.y[isTrace])
        return True

    def copySlitOffsets(self, detectorMap, spatialOffsets, spectralOffsets):
        """Set specified slit offsets

        Parameters
        ----------
        detectorMap : `pfs.drp.stella.OpticalModelDetectorMap`
            DetectorMap on which to set the slit offsets.
        spatialOffsets, spectralOffsets : `numpy.ndarray` of `float`
            Spatial and spectral offsets to use, in the directions of
            increasing x and y (as from
            `pfs.drp.stella.getPhysicalSlitOffsets`), so that they can come
            from any type of `DetectorMap`.
        """
        if spatialOffsets is None or spectralOffsets is None:
            self.log.warning("No slit offsets provided")
            return
        if (np.all(spatialOffsets == 0) or np.all(spectralOffsets == 0)) and not self.config.doSlitOffsets:
            self.log.warn("All provided slit offsets are zero; consider using doSlitOffsets=True")
        detectorMap.setPhysicalSlitOffsets(spatialOffsets, spectralOffsets)

    def calculateBaseResiduals(self, base, lines):
        """Calculate position residuals w.r.t. base detectorMap

        Parameters
        ----------
        base : `pfs.drp.stella.DetectorMap`
            Base detectorMap.
        lines : `ArcLineSet`
            Original line measurements (NOT the residuals).

        Returns
        -------
        residuals : `ArcLineResidualsSet`
            Arc line position residuals.
        """
        xx = lines.x.astype(float)
        yy = lines.y.astype(float)
        base, xx, yy = self.removeDetectorDistortions(base, xx, yy)

        isTrace = lines.description == "Trace"
        isLine = ~isTrace
        points = np.full((len(lines), 2), np.nan, dtype=float)
        points[isLine] = base.findPoint(lines.fiberId[isLine], lines.wavelength[isLine])
        # Traces are evaluated at their wavelength, not their row: the fitted distortion moves a trace
        # along itself (in y) as well as across (in x), so the same row in the base and in the final
        # detectorMap don't correspond. Only the x position of a trace is used in the fit.
        traceIndex = np.flatnonzero(isTrace)
        hasWavelength = np.isfinite(lines.wavelength[traceIndex])
        withWavelength = traceIndex[hasWavelength]
        withoutWavelength = traceIndex[~hasWavelength]
        if withWavelength.size > 0:
            points[withWavelength] = base.findPoint(
                lines.fiberId[withWavelength], lines.wavelength[withWavelength]
            )
        if withoutWavelength.size > 0:
            points[withoutWavelength, 0] = base.getXCenter(
                lines.fiberId[withoutWavelength], yy[withoutWavelength]
            )
            points[withoutWavelength, 1] = yy[withoutWavelength]

        # Measurement minus model: our fitted distortions get added to the model
        dx = xx - points[:, 0]
        dy = yy - points[:, 1]

        if self.debugInfo.baseResiduals:
            import matplotlib.pyplot as plt
            import matplotlib.cm
            from matplotlib.colors import Normalize
            from pfs.drp.stella.utils.display import addColorbar
            cmap = matplotlib.cm.rainbow
            fig, axes = plt.subplots(ncols=3)

            good = self.getGoodLines(lines, base.getDispersionAtCenter())
            good &= np.all(np.isfinite(points), axis=1)
            magnitude = np.hypot(dx[good], dy[good])
            norm = Normalize()
            norm.autoscale(magnitude)
            axes[0].quiver(
                xx[good],
                yy[good],
                dx[good],
                dy[good],
                color=cmap(norm(magnitude)),
                scale=1,
                angles="xy",
                scale_units="xy",
            )
            axes[0].set_xlabel("Spatial (pixels)")
            axes[0].set_ylabel("Spectral (pixels)")
            axes[0].set_title("Offsets")
            addColorbar(fig, axes[0], cmap, norm, "Offset (pixels)")

            norm = Normalize()
            norm.autoscale(dx[good])
            axes[1].scatter(
                lines.fiberId[good],
                lines.wavelength[good],
                color=cmap(norm(dx[good])),
                marker=".",
            )
            axes[1].set_xlabel("fiberId")
            axes[1].set_ylabel("Wavelength (nm)")
            axes[1].set_title("Spatial offset")
            addColorbar(fig, axes[1], cmap, norm, "Spatial offset (pixels)")
            norm = Normalize()
            norm.autoscale(dy[good])
            axes[2].scatter(
                lines.fiberId[good],
                lines.wavelength[good],
                color=cmap(norm(dy[good])),
                marker=".",
            )
            axes[2].set_xlabel("fiberId")
            axes[2].set_ylabel("Wavelength (nm)")
            axes[2].set_title("Spectral offset")
            addColorbar(fig, axes[2], cmap, norm, "Spectral offset (pixels)")
            fig.subplots_adjust(wspace=0.75)
            plt.show()

        return ArcLineResidualsSet.fromColumns(
            fiberId=lines.fiberId,
            wavelength=lines.wavelength,
            x=dx,
            y=dy,
            xOrig=lines.x,
            yOrig=lines.y,
            xBase=points[:, 0],
            yBase=points[:, 1],
            xErr=lines.xErr,
            yErr=lines.yErr,
            xx=lines.xx,
            yy=lines.yy,
            xy=lines.xy,
            flux=lines.flux,
            fluxErr=lines.fluxErr,
            fluxNorm=lines.fluxNorm,
            flag=lines.flag | np.any(np.isnan(points), axis=1),
            status=lines.status,
            description=lines.description,
            transition=lines.transition,
            source=lines.source,
        )

    def calculateWeights(self, lines: ArcLineSet):
        """Calculate weights for line measurements

        Weights are applied based on the species.

        Parameters
        ----------
        lines : `ArcLineSet`
            Line measurements.

        Returns
        -------
        weights : `numpy.ndarray` of `float`
            Weights for each line measurement.
        """
        weights = np.ones(len(lines), dtype=float)
        for species in self.config.weightings:
            selectSpecies = lines.description == species
            if np.any(selectSpecies):
                weights[selectSpecies] = self.config.weightings[species]
        return weights

    def selectReserved(self, good: np.ndarray, seed: int = 0) -> np.ndarray:
        """Select lines to reserve from the fit

        Parameters
        ----------
        good : `numpy.ndarray` of `bool`
            Flags indicating which lines are good.
        seed : `int`
            Seed for random number generator.

        Returns
        -------
        reserved : `numpy.ndarray` of `bool`
            Flags indicating which lines are reserved: a fraction
            ``reserveFraction`` of the ``good`` lines.
        """
        numGood = good.sum()
        rng = np.random.RandomState(seed)
        numReserved = int(self.config.reserveFraction*numGood + 0.5)
        reservedIndices = rng.choice(np.arange(numGood, dtype=int), replace=False, size=numReserved)
        reserved = np.zeros_like(good)
        select = np.zeros(numGood, dtype=bool)
        select[reservedIndices] = True
        reserved[good] = select
        return reserved

    def fitDistortion(self, bbox, lines, weights, dispersion, seed=0, DistortionClass=None, reserved=None):
        """Fit a distortion model

        The statistics of the final fit and of the reserved lines are recorded
        in the task metadata as ``fit*`` and ``reserved*``
        (`recordFitStatistics`), with ``fitNumAvailable``, the number of good
        lines that were not reserved, and ``reservedNumAvailable``, the number
        of reserved lines (before outlier rejection). The RMS that the
        reserved-lines log message reports is ``reservedXRobustRms``,
        ``reservedYRobustRms``; ``reservedDof`` subtracts no parameters, since
        the model was not fit to those lines. The ``reserved*`` statistics are
        after the same outlier rejection as the lines used in the fit, for a
        like-for-like comparison; ``reservedAll*`` are for all the reserved
        lines, without the outlier rejection. A later failure (e.g., in a following trace iteration)
        leaves these in place: the ``final*`` keys of `measureQuality` mark a
        fit that completed.

        Parameters
        ----------
        bbox : `lsst.geom.Box2I`
            Bounding box for detector.
        lines : `pfs.drp.stella.ArcLineSet`
            Arc line measurements.
        weights : `numpy.ndarray` of `float`
            Weights for each line. This excludes the weighting that comes from
            the measurement errors, and should be the square root of the usual
            weighting applied to the Fisher matrix.
        dispersion : `float`
            Wavelength dispersion (nm/pixel); for interpreting RMS in logging
            and plotting.
        seed : `int`
            Seed for random number generator used for selecting reserved lines.
        DistortionClass : subclass of `pfs.drp.stella.Distortion`
            Class to use for distortion. If ``None``, uses
            `MosaicPolynomialDistortion`.
        reserved : `numpy.ndarray` of `bool`, optional
            Flags indicating which lines to reserve from the fit (only those
            that are good are reserved). If ``None``, the lines are selected
            with `selectReserved` using the ``seed``.

        Returns
        -------
        distortion : DistortionClass
            Model that was fit to the data.
        xResid, yResid : `numpy.ndarray` of `float`
            Fit residual in x,y for each of the ``lines`` (pixels).
        xRms, yRms : `float`
            Residual RMS in x,y (pixels)
        chi2 : `float`
            Fit chi^2.
        soften : `tuple` (`float`, `float`), optional
            Systematic error in x and y that was applied to measured errors
            (pixels).
        used : `numpy.ndarray` of `bool`
            Array indicating which lines were used in the fit.
        reserved : `numpy.ndarray` of `bool`
            Array indicating which lines were reserved from the fit.

        Raises
        ------
        FittingError
            If the data is not of sufficient quality to fit.
        """
        if DistortionClass is None:
            DistortionClass = MosaicPolynomialDistortion
        good = self.getGoodLines(lines, dispersion)
        numGood = good.sum()
        isLine = lines.description != "Trace"

        if reserved is None:
            reserved = self.selectReserved(good, seed)
        else:
            reserved = reserved & good
        numReserved = reserved.sum()

        # Errors used in rejection
        xErr = np.hypot(lines.xErr, self.config.soften)
        yErr = np.hypot(lines.yErr, self.config.soften)

        used = good & ~reserved
        result = None
        resultUsed = None  # Selection with which the current result was fit
        fiberIndices = getGroupIndices(lines.fiberId) if self.config.doSlitOffsets else None
        if self.debugInfo.residuals:
            self.plotResiduals(lines, lines.x, lines.y, used, reserved, dispersion)

        for ii in range(self.config.iterations):
            result = self.fitModel(bbox, lines, used, weights, DistortionClass=DistortionClass, isLine=isLine)
            resultUsed = used.copy()
            self.log.debug(
                "Fit iteration %d: chi2=%f dof=%d xRMS=%f yRMS=%f (%f nm) from %d/%d lines",
                ii, result.chi2, result.dof, result.xRms, result.yRms, result.yRms*dispersion, used.sum(),
                numGood - numReserved
            )
            self.log.debug("Fit iteration %d: %s", ii, result.distortion)
            if self.debugInfo.plot:
                self.plotModel(lines, used, result)
            if self.debugInfo.residuals:
                self.plotResiduals(lines, result.xResid, result.yResid, used, reserved, dispersion)
            with np.errstate(invalid="ignore"):
                stats = self.getRejectionStatistics(result, lines, used, isLine, fiberIndices)
                if self.config.doRejectBadLines:
                    # A bad line with high signal-to-noise can drag the fit, causing the outlier rejection to
                    # reject the good lines instead. So we reject bad lines and refit before rejecting
                    # outliers. Bad lines may only become apparent in later iterations (once the outliers
                    # have been rejected), so we test for them in every iteration. But the drag is worst in
                    # the first iteration, so we only refit there; in later iterations, the bad lines are
                    # simply excluded from the next fit, which saves refitting.
                    keepLines = self.rejectBadLines(stats, lines)
                    rejectedBad = np.any(used & ~keepLines)
                    used &= keepLines
                    reserved &= keepLines
                    if rejectedBad and ii == 0:
                        result = self.fitModel(
                            bbox, lines, used, weights, DistortionClass=DistortionClass, isLine=isLine
                        )
                        resultUsed = used.copy()
                        self.log.debug(
                            "Fit iteration %d after rejecting bad lines: chi2=%f dof=%d xRMS=%f yRMS=%f "
                            "(%f nm) from %d/%d lines",
                            ii, result.chi2, result.dof, result.xRms, result.yRms, result.yRms*dispersion,
                            used.sum(), numGood - numReserved
                        )
                        stats = self.getRejectionStatistics(result, lines, used, isLine, fiberIndices)
                newUsed = used & self.rejectOutliers(stats, xErr, yErr)

            self.log.debug("Rejecting %d/%d lines in iteration %d", used.sum() - newUsed.sum(),
                           used.sum(), ii)
            if np.all(newUsed == used):
                # Converged
                break
            used = newUsed

        if resultUsed is None or not np.array_equal(used, resultUsed):
            result = self.fitModel(bbox, lines, used, weights, DistortionClass=DistortionClass, isLine=isLine)
        # Otherwise, the selection hasn't changed since the last fit, so refitting would give the same result
        self.log.info("Final fit: "
                      "chi2=%f dof=%d xRMS=%f yRMS=%f (%f nm) xSoften=%f ySoften=%f from %d/%d lines (%s)",
                      result.chi2, result.dof, result.xRms, result.yRms, result.yRms*dispersion,
                      result.xSoften, result.ySoften, used.sum(), numGood - numReserved,
                      getDescriptionCounts(lines.description, used))
        recordFitStatistics(self.metadata, "fit", result)
        self.metadata["fitNumAvailable"] = int(numGood - numReserved)
        fit = self.evaluateModel(result.distortion, lines.xBase, lines.yBase, isLine)
        soften = (self.config.soften, self.config.soften)
        # Apply the same outlier rejection to the reserved lines as was applied to the lines used in the
        # fit, so the statistics are comparable. The reserved lines weren't used in the fit, so there are
        # no parameters to subtract from the degrees of freedom.
        with np.errstate(invalid="ignore"):
            stats = self.getRejectionStatistics(result, lines, used, isLine, fiberIndices)
            reservedKeep = reserved & self.rejectOutliers(stats, xErr, yErr)
        reservedStats = calculateFitStatistics(
            fit, lines, reservedKeep, 0, soften, isTrace=~isLine, distortion=result.distortion
        )
        self.log.info("Fit quality from reserved lines: "
                      "chi2=%f xRMS=%f yRMS=%f (%f nm) xSoften=%f ySoften=%f from %d/%d lines (%.1f%%) (%s)",
                      reservedStats.chi2, reservedStats.xRobustRms, reservedStats.yRobustRms,
                      reservedStats.yRobustRms*dispersion, reservedStats.xSoften, reservedStats.ySoften,
                      reservedKeep.sum(), reserved.sum(), reserved.sum()/numGood*100,
                      getDescriptionCounts(lines.description, reservedKeep))
        recordFitStatistics(self.metadata, "reserved", reservedStats)
        self.metadata["reservedNumAvailable"] = int(reserved.sum())
        # Without outlier rejection, which shows what the rejection is removing
        reservedAllStats = calculateFitStatistics(fit, lines, reserved, 0, soften, isTrace=~isLine)
        self.log.info("Fit quality from all reserved lines (no rejection): "
                      "chi2=%f xRMS=%f yRMS=%f xSoften=%f ySoften=%f from %d lines",
                      reservedAllStats.chi2, reservedAllStats.xRobustRms, reservedAllStats.yRobustRms,
                      reservedAllStats.xSoften, reservedAllStats.ySoften, reservedAllStats.selection.sum())
        recordFitStatistics(self.metadata, "reservedAll", reservedAllStats)
        self.log.debug("    Final fit model: %s", result.distortion)
        result.reserved = reserved
        if self.debugInfo.plot:
            self.plotModel(lines, used, result)
        if self.debugInfo.distortion:
            self.plotDistortion(result.distortion, lines, used)
        if self.debugInfo.residuals:
            self.plotResiduals(lines, result.xResid, result.yResid, used, reserved, dispersion)
        return result

    def fitModel(self, bbox, lines, select, weights, soften=None, DistortionClass=None, isLine=None):
        """Fit a model to the arc lines

        Parameters
        ----------
        bbox : `lsst.geom.Box2I`
            Bounding box for detector.
        lines : `pfs.drp.stella.ArcLineSet`
            Arc line measurements.
        select : `numpy.ndarray` of `bool`
            Flags indicating which of the ``lines`` are to be fit.
        weights : `numpy.ndarray` of `float`
            Weights for each line. This excludes the weighting that comes from
            the measurement errors, and should be the square root of the usual
            weighting applied to the Fisher matrix.
        soften : `tuple` (`float`, `float`), optional
            Systematic error in x and y to add in quadrature to measured errors
            (pixels).
        DistortionClass : subclass of `pfs.drp.stella.Distortion`
            Class to use for distortion. If ``None``, uses
            `MosaicPolynomialDistortion`.
        isLine : `numpy.ndarray` of `bool`, optional
            Which of the ``lines`` are lines (rather than traces). Calculated
            from the ``lines`` if not provided; providing it avoids an
            expensive string comparison.

        Returns
        -------
        distortion : DistortionClass
            Distortion model that was fit to the data.
        xResid, yResid : `numpy.ndarray` of `float`
            Fit residual in x,y for each of the ``lines`` (pixels).
        xRms, yRms : `float`
            Residual RMS in x,y (pixels)
        chi2 : `float`
            Fit chi^2.
        soften : `float`
            Systematic error that was applied to measured errors (pixels).

        Raises
        ------
        FittingError
            If the data is not of sufficient quality to fit.
        """
        if not np.any(select):
            raise FittingError("No selected lines to fit")
        if isLine is None:
            isLine = lines.description != "Trace"
        # Only lines constrain the y distortion: traces have a wavelength for each row, so would count as
        # many discrete wavelengths.
        # Equivalent to len(set(...)), but much faster
        numWavelengths = len(np.unique(lines.wavelength[select & isLine], equal_nan=False))
        fitY = numWavelengths >= self.config.minNumWavelengths
        if not fitY:
            if not np.any(select & ~isLine):
                raise FittingError(f"Insufficient discrete wavelengths ({numWavelengths} vs "
                                   f"{self.config.minNumWavelengths} required)")
            # The traces constrain x, but nothing constrains y: leave y alone (no lines contribute)
            if numWavelengths > 0:
                self.log.warning("Insufficient discrete wavelengths (%d vs %d required): not fitting y",
                                 numWavelengths, self.config.minNumWavelengths)
        if DistortionClass is None:
            DistortionClass = MosaicPolynomialDistortion
        if soften is None:
            soften = (self.config.soften, self.config.soften)
        xSoften, ySoften = soften

        xx = lines.x[select].astype(float)
        yy = lines.y[select].astype(float)
        xBase = lines.xBase[select]
        yBase = lines.yBase[select]
        with np.errstate(invalid="ignore", divide="ignore"):
            xErr = np.hypot(lines.xErr[select].astype(float), xSoften)/weights[select]
            yErr = np.where(~isLine[select] | (not fitY), np.inf,
                            np.hypot(lines.yErr[select].astype(float), ySoften)/weights[select])

        # The correction for applying the right CCD affine transform at the
        # distorted position depends on the solution, so we iterate.
        correction = np.zeros((xx.size, 2), dtype=float)
        numIterations = max(self.config.mosaicIterations, 1)
        for iteration in range(numIterations):
            distortion = self.fitModelImpl(
                Box2D(bbox),
                xBase,
                yBase,
                xx - correction[:, 0],
                yy - correction[:, 1],
                xErr,
                yErr,
                isLine[select],
                DistortionClass,
            )
            if not isinstance(distortion, MosaicPolynomialDistortion) or iteration == numIterations - 1:
                break  # Correction not needed
            correction = self.calculateMosaicCorrection(distortion, xBase, yBase)
        fit = self.evaluateModel(distortion, lines.xBase, lines.yBase, isLine)

        return calculateFitStatistics(
            fit, lines, select, distortion.getNumParameters(), soften, isTrace=~isLine, distortion=distortion
        )

    def fitModelImpl(
        self,
        bbox: Box2D,
        xBase: np.ndarray,
        yBase: np.ndarray,
        xMeas: np.ndarray,
        yMeas: np.ndarray,
        xErr: np.ndarray,
        yErr: np.ndarray,
        isLine: np.ndarray,
        DistortionClass: Type[Distortion],
    ) -> Distortion:
        """Implementation for fitting the distortion model

        We've gathered and formatted all the data; this method encapsulates the
        actual fitting, allowing it to be easily overridden by subclasses.

        Parameters
        ----------
        bbox : `lsst.geom.Box2D`
            Bounding box for detector.
        xBase, yBase : `numpy.ndarray` of `float`
            Base position for each line (pixels).
        xMeas, yMeas : `numpy.ndarray` of `float`
            Measured position for each line (pixels).
        xErr, yErr : `numpy.ndarray` of `float`
            Error in measured position for each line (pixels).
        isLine : `numpy.ndarray` of `bool`
            Is this point a line? Otherwise, it's a trace, which has no
            spectral measurement.
        DistortionClass : subclass of `pfs.drp.stella.Distortion`
            Class to use for distortion.

        Returns
        -------
        distortion : `pfs.drp.stella.Distortion`
            Distortion model that was fit to the data.
        """
        return DistortionClass.fit(
            self.config.order,
            bbox,
            xBase,
            yBase,
            xMeas,
            yMeas,
            xErr,
            yErr,
            isLine,
            self.config.lsqThreshold,
            self.config.forced or None,
            self.config.parameters or None,
        )

    def evaluateModel(
        self,
        distortion: Distortion,
        xBase: np.ndarray,
        yBase: np.ndarray,
        isLine: np.ndarray,
    ) -> np.ndarray:
        """Evaluate the distortion model

        Parameters
        ----------
        distortion : `Distortion`
            Distortion model to evaluate.
        xBase, yBase : `numpy.ndarray` of `float`
            Base position for each line (pixels).
        isLine : `numpy.ndarray` of `bool`
            Is this point a line? Otherwise, it's a trace, which has no
            spectral measurement (its spectral residual is zero by
            construction), so the spectral model is set to zero.

        Returns
        -------
        fit : `numpy.ndarray` of `float`, shape ``(N, 2)``
            Fitted position for each line (pixels).
        """
        fit = distortion(xBase, yBase)
        fit += self.calculateMosaicCorrection(distortion, xBase, yBase)
        fit[~isLine, 1] = 0.0
        return fit

    def calculateMosaicCorrection(
        self, distortion: Distortion, xBase: np.ndarray, yBase: np.ndarray
    ) -> np.ndarray:
        """Calculate the correction for the right CCD of a mosaic distortion

        The `MosaicPolynomialDistortion` applies its affine transform for the
        right CCD at the base position, but the `OpticalModelDetectorMap`
        applies it (through the `DetectorModel`) at the distorted position.
        The difference is the linear part of the affine transform applied to
        the (normalized) polynomial distortion. This correction is to be added
        to the `MosaicPolynomialDistortion` evaluation to get the position
        produced by the `OpticalModelDetectorMap`.

        Parameters
        ----------
        distortion : `Distortion`
            Distortion model. The correction is zero unless this is a
            `MosaicPolynomialDistortion`.
        xBase, yBase : `numpy.ndarray` of `float`
            Base position for each line (pixels).

        Returns
        -------
        correction : `numpy.ndarray` of `float`, shape ``(N, 2)``
            Correction to the distortion for each line (pixels).
        """
        correction = np.zeros((len(xBase), 2), dtype=float)
        if not isinstance(distortion, MosaicPolynomialDistortion):
            return correction
        onRightCcd = distortion.getOnRightCcd(np.asarray(xBase, dtype=float))
        if not np.any(onRightCcd):
            return correction
        poly = PolynomialDistortion(
            distortion.getOrder(),
            distortion.getRange(),
            distortion.getXCoefficients(),
            distortion.getYCoefficients(),
        )
        polyDistortion = poly(
            np.asarray(xBase[onRightCcd], dtype=float), np.asarray(yBase[onRightCcd], dtype=float)
        )
        fitRange = distortion.getRange()
        scale = np.array([2.0/fitRange.getWidth(), 2.0/fitRange.getHeight()])
        linear = distortion.getAffine().getLinear().getMatrix()
        correction[onRightCcd] = (polyDistortion*scale) @ linear.T
        return correction

    def measureQuality(self, lines: ArcLineSet, detectorMap: DetectorMap, selection, numParameters) -> Struct:
        """Measure and log fit quality information

        Returned results apply to the entire fit, but we calculate and log
        statistics for smaller sub-sections of the data.

        The statistics are also recorded in the task metadata
        (`recordFitStatistics`): ``final*`` for the entire fit,
        ``finalLines*`` and ``finalTraces*`` for the lines and traces
        separately (with no parameters subtracted from the degrees of
        freedom), and arrays
        ``species*`` (per ``speciesName``) and ``qaFiber*`` (per
        ``qaFiberId``) for the sub-sections.

        Parameters
        ----------
        lines : `ArcLineSet`
            Line measurements.
        detectorMap : `DetectorMap`
            Final fit detectorMap, mapping fiberId,wavelength to x,y.
        selection : `numpy.ndarray` of `bool`
            Boolean array indicating which lines are good (not rejected during
            fit).
        numParameters : `int` or `tuple` (`float`, `float`)
            Number of parameters in fitting: total, or for x and y separately.

        Returns
        -------
        xResid, yResid : `numpy.ndarray` of `float`
            Fit residual in x,y for each of the ``lines`` (pixels).
        xRms, yRms : `float`
            Weighted RMS residual in x,y (pixels).
        xRobustRms, yRobustRms : `float`
            Robust RMS (from IQR) residual in x,y (pixels).
        chi2 : `float`
            Fit chi^2.
        dof : `float`
            Degrees of freedom.
        num : `int`
            Number of points selected.
        numParameters : `float`
            Number of parameters in fit.
        selection : `numpy.ndarray` of `bool`
            Selection used in calculating statistics.
        soften : `tuple` (`float`, `float`), optional
            Systematic error in x and y that was applied to measured errors
            (pixels) in chi^2 calculation.
        xSoften, ySoften : `float`
            Calculated systematic errors required to soften errors to attain
            chi^2/dof = 1.
        detectorMap : `DetectorMap`
            DetectorMap used to calculate fit statistics.
        """
        isTrace = lines.description == "Trace"
        isLine = ~isTrace
        fitPosition = np.full((len(lines), 2), np.nan, dtype=float)
        if np.any(isLine):
            fitPosition[isLine] = detectorMap.findPoint(lines.fiberId[isLine], lines.wavelength[isLine])
        if np.any(isTrace):
            fitPosition[isTrace, 0] = detectorMap.getXCenter(lines.fiberId[isTrace], lines.y[isTrace])
            fitPosition[isTrace, 1] = np.nan
        results = calculateFitStatistics(
            fitPosition, lines, selection, numParameters, isTrace=isTrace, detectorMap=detectorMap
        )
        self.log.info("Final result: chi2=%f dof=%d xRMS=%f yRMS=%f xSoften=%f ySoften=%f from %d lines (%s)",
                      results.chi2, results.dof, results.xRms, results.yRms,
                      results.xSoften, results.ySoften, results.selection.sum(),
                      getDescriptionCounts(lines.description, results.selection))
        recordFitStatistics(self.metadata, "final", results)

        # Lines and traces separately: x mixes many traces with few lines, and they have different errors
        for name, subset in (("Lines", isLine), ("Traces", isTrace)):
            stats = calculateFitStatistics(fitPosition, lines, selection & subset, 0, isTrace=isTrace)
            self.log.info(
                "Final %s: chi2/dof=%f xRobustRms=%f yRobustRms=%f xSoften=%f ySoften=%f from %d points",
                name.lower(), stats.chi2/stats.dof if stats.dof > 0 else np.nan,
                stats.xRobustRms, stats.yRobustRms, stats.xSoften, stats.ySoften, stats.selection.sum(),
            )
            recordFitStatistics(self.metadata, "final" + name, stats)

        speciesNames = sorted(set(lines.description))
        speciesStats = []
        for descr in speciesNames:
            choose = selection & (lines.description == descr)
            stats = calculateFitStatistics(fitPosition, lines, choose, 0, isTrace=isTrace)
            self.log.info(
                "Stats for %s: chi2=%f dof=%d xRMS=%f yRMS=%f xSoften=%f ySoften=%f from %d lines (%s)",
                descr, stats.chi2, stats.dof, stats.xRms, stats.yRms,
                stats.xSoften, stats.ySoften, stats.selection.sum(),
                getDescriptionCounts(lines.description, stats.selection),
            )
            speciesStats.append(stats)
        self.metadata["speciesName"] = [str(descr) for descr in speciesNames]
        recordFitStatisticsArrays(self.metadata, "species", speciesStats)

        fiberId = np.array(sorted(set(lines.fiberId[selection])))
        # Fewer fibers than qaNumFibers would repeat some
        qaFiberId = np.unique(fiberId[np.linspace(0, len(fiberId) - 1, self.config.qaNumFibers, dtype=int)])
        qaFiberStats = []
        for ff in qaFiberId:
            choose = selection & (lines.fiberId == ff)
            stats = calculateFitStatistics(fitPosition, lines, choose, 0, isTrace=isTrace)
            self.log.info("Stats for fiberId=%d: chi2=%f dof=%d xRMS=%f yRMS=%f xSoften=%f ySoften=%f "
                          "from %d lines (%s)",
                          ff, stats.chi2, stats.dof, stats.xRms, stats.yRms,
                          stats.xSoften, stats.ySoften, stats.selection.sum(),
                          getDescriptionCounts(lines.description, stats.selection))
            qaFiberStats.append(stats)
        self.metadata["qaFiberId"] = [int(ff) for ff in qaFiberId]
        recordFitStatisticsArrays(self.metadata, "qaFiber", qaFiberStats)

        if self.log.isEnabledFor(self.log.DEBUG):
            good = self.getGoodLines(lines) & (lines.description != "Trace")
            for wl in sorted(set(lines.wavelength[good].tolist())):
                choose = good & (lines.wavelength == wl)
                description = ", ".join(set(lines.description[choose]))
                stats = calculateFitStatistics(fitPosition, lines, choose, 0, isTrace=isTrace)
                self.log.info("Stats for wavelength=%f (%s): chi2=%f dof=%d xRMS=%f yRMS=%f "
                              "xSoften=%f ySoften=%f from %d fibers (%s)",
                              wl, description, stats.chi2, stats.dof, stats.xRms, stats.yRms,
                              stats.xSoften, stats.ySoften, stats.selection.sum(),
                              getDescriptionCounts(lines.description, stats.selection))

        return results

    def getRejectionStatistics(
        self,
        result: Struct,
        lines: ArcLineSet,
        used: np.ndarray,
        isLine: np.ndarray,
        fiberIndices: dict[int, np.ndarray] | None = None,
    ) -> Struct:
        """Get the fit statistics to use for rejection

        If we're fitting slit offsets, there may be fiber-specific offsets, so
        we remove those before applying rejection.

        Parameters
        ----------
        result : `lsst.pipe.base.Struct`
            Fit statistics; the output of ``calculateFitStatistics``.
        lines : `pfs.drp.stella.ArcLineSet`
            Arc line measurements.
        used : `np.ndarray` of `bool`
            Array indicating which lines were used in the fit.
        isLine : `np.ndarray` of `bool`
            Array indicating which measurements are of lines (as opposed to
            traces).
        fiberIndices : `dict` mapping `int` to `numpy.ndarray` of `int`
            Indices of the ``lines`` for each fiberId (from
            `getGroupIndices`). Calculated if not provided.

        Returns
        -------
        stats : `lsst.pipe.base.Struct`
            Fit statistics to use for rejection, with ``xResid``, ``yResid``,
            ``isTrace``, ``selection``, ``xRobustRms`` and ``yRobustRms``.
        """
        if not self.config.doSlitOffsets:
            return result
        if fiberIndices is None:
            fiberIndices = getGroupIndices(lines.fiberId)
        xResid = result.xResid.copy()
        yResid = result.yResid.copy()
        for thisFiber in fiberIndices.values():
            choose = thisFiber[used[thisFiber]]
            if choose.size == 0:
                continue
            # Offsets are measured from the lines used in the fit, but applied to all lines of the fiber
            # (e.g., so that the reserved lines can be treated the same way).
            xResid[thisFiber] -= np.median(result.xResid[choose])
            yChoose = choose[isLine[choose]]
            if yChoose.size > 0:
                yResid[thisFiber] -= np.median(result.yResid[yChoose])
        xSelection = used & np.isfinite(xResid)
        ySelection = xSelection & isLine & np.isfinite(yResid)
        return Struct(
            xResid=xResid,
            yResid=yResid,
            isTrace=result.isTrace,
            selection=xSelection,
            xRobustRms=robustRms(xResid[xSelection]) if np.any(xSelection) else np.nan,
            yRobustRms=robustRms(yResid[ySelection]) if np.any(ySelection) else np.nan,
        )

    def rejectOutliers(self, fitStats: Struct, xErr: np.ndarray, yErr: np.ndarray) -> np.ndarray:
        """Reject outliers from distortion fit

        Parameters
        ----------
        fitStats : `lsst.pipe.base.Struct`
            Fit statistics; the output of ``calculateFitStatistics``.
        xErr, yErr : `np.ndarray`
            Errors in x and y (pixels).

        Returns
        -------
        keep : `np.ndarray` of `bool`
            Array indicating which points should be kept.
        """
        xSoften = fitStats.xRobustRms if np.isfinite(fitStats.xRobustRms) else 0.0
        ySoften = fitStats.yRobustRms if np.isfinite(fitStats.yRobustRms) else 0.0
        xResid = np.abs(fitStats.xResid/np.hypot(xErr, xSoften))
        yResid = np.abs(fitStats.yResid/np.hypot(yErr, ySoften))
        keep = (xResid < self.config.rejection) & ((yResid < self.config.rejection) | fitStats.isTrace)
        minKeepFrac = 1.0 - self.config.maxRejectionFrac
        selection = fitStats.selection
        if (keep & selection).sum() < minKeepFrac*selection.sum():
            xResidLimit = np.percentile(xResid[selection], minKeepFrac*100)
            # Traces have no spectral residual, so they don't contribute to the spectral limit
            ySelection = selection & ~fitStats.isTrace & np.isfinite(yResid)
            yResidLimit = (
                np.percentile(yResid[ySelection], minKeepFrac*100) if np.any(ySelection) else np.inf
            )
            keep = (xResid < xResidLimit) & ((yResid < yResidLimit) | fitStats.isTrace)
            self.log.debug(
                "Standard rejection limit (%f) too severe; using %f, %f",
                self.config.rejection,
                xResidLimit,
                yResidLimit
            )
        return keep

    def rejectBadLines(self, fitStats: Struct, lines: ArcLineSet) -> np.ndarray:
        """Reject bad lines from distortion fit

        A reference line whose median spectral residual departs from the
        consensus (median) of the other lines by more than the threshold is
        rejected for all fibers. This rejects bad entries in the line list that
        haven't been manually flagged (e.g., misidentifications and blends).

        The comparison is with the other lines rather than the fit, since a bad
        line with high signal-to-noise can drag the fit. The threshold is
        ``rejection`` times the (MAD-based) scatter of the per-line medians, but
        no less than ``badLineMinThreshold``. Only lines with at least
        ``badLineMinNum`` measurements are tested; the remainder are left to the
        standard outlier rejection.

        Parameters
        ----------
        fitStats : `lsst.pipe.base.Struct`
            Fit statistics; the output of ``getRejectionStatistics``.
        lines : `pfs.drp.stella.ArcLineSet`
            Arc line measurements.

        Returns
        -------
        keep : `np.ndarray` of `bool`
            Array indicating which points should be kept.
        """
        keep = np.ones(len(lines), dtype=bool)
        isLine = ~fitStats.isTrace
        select = fitStats.selection & isLine & np.isfinite(fitStats.yResid)
        wavelength = lines.wavelength[select]
        yResid = fitStats.yResid[select]

        # Median residual for each line with enough measurements
        order = np.argsort(wavelength, kind="stable")
        unique, start, counts = np.unique(wavelength[order], return_index=True, return_counts=True)
        enough = counts >= self.config.badLineMinNum
        if enough.sum() < self.config.minNumWavelengths:
            return keep
        sortedResid = yResid[order]
        unique = unique[enough]
        medians = np.array(
            [np.median(sortedResid[ss:ss + nn]) for ss, nn in zip(start[enough], counts[enough])]
        )

        consensus = np.median(medians)
        scatter = 1.4826*np.median(np.abs(medians - consensus))
        threshold = max(self.config.rejection*scatter, self.config.badLineMinThreshold)
        badLines = unique[np.abs(medians - consensus) > threshold]
        self.log.debug(
            "Rejecting %d/%d lines with median residual departing from %f by more than %f pixels: %s",
            len(badLines), len(unique), consensus, threshold, badLines
        )
        keep[isLine & np.isin(lines.wavelength, badLines)] = False
        return keep

    def lineQa(self, lines, detectorMap):
        """Check the quality of the model fit by looking at the lines

        We match the same lines from different fibers and compare the RMS with
        the measurement errors. The results are logged and plotted.

        Parameters
        ----------
        lines : `pfs.drp.stella.ArcLineSet`
            Arc line measurements.
        detectorMap : `pfs.drp.stella.DetectorMap`
            Mapping of fiberId,wavelength to x,y.
        """
        matches = defaultdict(list)
        num = len(lines.fiberId)
        for ii in range(num):
            matches[lines.wavelength[ii]].append(ii)
        model = detectorMap.model
        stdev = []
        error = []
        for wl in sorted(matches.keys()):
            if len(matches[wl]) < 10:
                continue
            indices = np.array(matches[wl])
            fit = np.array([detectorMap.findWavelength(lines.fiberId[ii], lines.y[ii]) for ii in indices])
            resid = (fit - wl)/model.getScaling().dispersion
            self.log.info("Line %f: rms residual=%f, mean error=%f num=%d",
                          wl, robustRms(resid), np.median(lines.yErr[indices]), len(indices))
            stdev.append(robustRms(resid))
            error.append(np.median(lines.yErr[indices]))

        import matplotlib.pyplot as plt
        plt.plot(error, stdev, 'ko')
        plt.xlabel("Median centroid error")
        plt.ylabel("Fit RMS")
        plt.show()

    def plotModel(self, lines, good, result):
        """Plot the model fit result

        Parameters
        ----------
        lines : `pfs.drp.stella.ArcLineSet`
            Arc line measurements.
        good : `numpy.ndarray` of `bool`
            Flags indicating which of the ``lines`` are to be fit.
        result : `lsst.pipe.base.Struct`
            Results from ``fitModel``.
        """
        import matplotlib.pyplot as plt
        import matplotlib.cm
        from matplotlib.colors import Normalize
        from mpl_toolkits.axes_grid1 import make_axes_locatable

        xErr = lines.xErr
        yErr = lines.yErr
        if result.soften > 0:
            xErr = np.hypot(result.soften, xErr)
            yErr = np.hypot(result.soften, yErr)

        xResid = result.xResid/xErr
        yResid = result.yResid/yErr

        fig, axes = plt.subplots(2, 3)
        axes[0, 0].scatter(lines.x[good], xResid[good], marker=".", color="b")
        axes[0, 0].scatter(lines.x[~good], xResid[~good], marker=".", color="r")
        axes[0, 0].set_xlabel("Spatial")
        axes[0, 0].set_ylabel(r"\Delta Spatial (\sigma)")
        axes[0, 0].set_title("Spatial residuals")

        axes[1, 0].scatter(lines.y[good], yResid[good], marker=".", color="b")
        axes[1, 0].scatter(lines.y[~good], yResid[~good], marker=".", color="r")
        axes[1, 0].set_xlabel("Spectral")
        axes[1, 0].set_ylabel(r"\Delta Spectral (\sigma)")
        axes[1, 0].set_title("Spectral residuals")

        numFibers = result.distortion.getNumFibers()
        numLines = min(10, numFibers)
        fiberId = result.distortion.getFiberId()[np.linspace(0, numFibers, numLines, False, dtype=int)]
        wavelength = np.linspace(lines.wavelength.min(), lines.wavelength.max(), numLines)
        ff, wl = np.meshgrid(fiberId, wavelength)
        ff = ff.flatten()
        wl = wl.flatten()
        xy = result.distortion(ff, wl)
        xx = xy[:, 0]
        yy = xy[:, 1]

        for ii in range(numLines):
            select = ff == fiberId[ii]
            axes[0, 1].plot(xx[select], yy[select], 'k-')
            axes[1, 1].plot(xx[select], yy[select], 'k-')
            select = wl == wavelength[ii]
            axes[0, 1].plot(xx[select], yy[select], 'k-')
            axes[1, 1].plot(xx[select], yy[select], 'k-')
        axes[0, 1].scatter(lines.x[good], lines.y[good], marker=".", color="b")
        axes[0, 1].set_title("Good")
        axes[0, 1].set_xlabel("Spatial")
        axes[0, 1].set_ylabel("Spectral")
        axes[1, 1].scatter(lines.x[~good], lines.y[~good], marker=".", color="r")
        axes[1, 1].set_title("Rejected")
        axes[1, 1].set_xlabel("Spatial")
        axes[1, 1].set_ylabel("Spectral")

        cmap = matplotlib.cm.bwr

        norm = Normalize()
        norm.autoscale(xResid[good])
        ax = axes[0, 2]
        divider = make_axes_locatable(ax)
        cax = divider.append_axes('right', size='5%', pad=0.05)
        ax.scatter(lines.x[good], lines.y[good], marker=".", color=cmap(norm(xResid[good])))
        colors = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
        colors.set_array([])
        fig.colorbar(colors, cax=cax, orientation="vertical", label=r"\Delta Spatial (\sigma)")
        ax.set_title("Spatial offset")
        ax.set_xlabel("Spatial")
        ax.set_ylabel("Spectral")

        norm = Normalize()
        norm.autoscale(yResid[good])
        ax = axes[1, 2]
        divider = make_axes_locatable(ax)
        cax = divider.append_axes('right', size='5%', pad=0.05)
        ax.scatter(lines.x[good], lines.y[good], marker=".", color=cmap(norm(yResid[good])))
        colors = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
        colors.set_array([])
        fig.colorbar(colors, cax=cax, orientation="vertical", label=r"\Delta Spectral (\sigma)")
        ax.set_title("Spectral offset")
        ax.set_xlabel("Spatial")
        ax.set_ylabel("Spectral")

        fig.tight_layout()
        plt.show()

    def plotDistortion(self, distortion, lines, select):
        """Plot distortion field

        We plot the x and y distortions as a function of xi,eta.

        Parameters
        ----------
        distortion : `pfs.drp.stella.Distortion`
            Distortion model.
        lines : `pfs.drp.stella.ArcLineSet`
            Arc line measurements.
        select : `numpy.ndarray` of `bool`
            Flags indicating which of the ``lines`` are to be fit.
        """
        import matplotlib.pyplot as plt
        import matplotlib.cm
        from matplotlib.colors import Normalize
        from pfs.drp.stella.math import evaluatePolynomial, evaluateAffineTransform
        from pfs.drp.stella.utils.display import addColorbar

        numSamples = 1000
        cmap = matplotlib.cm.rainbow

        xyRange = distortion.getRange()
        xyModel = np.meshgrid(np.linspace(xyRange.getMinX(), xyRange.getMaxX(), numSamples),
                              np.linspace(xyRange.getMinY(), xyRange.getMaxY(), numSamples),
                              sparse=False)
        xModel = xyModel[0].flatten()
        yModel = xyModel[1].flatten()

        def calculateNorm(xx, yy):
            # Coordinates for plotting
            xNorm = (xx - xyRange.getMinX())/(xyRange.getMaxX() - xyRange.getMinX())
            yNorm = (yy - xyRange.getMinY())/(xyRange.getMaxY() - xyRange.getMinY())
            return xNorm, yNorm

        def getDistortion(poly):
            """Evaluate the polynomial without the linear terms

            Parameters
            ----------
            poly : `lsst.afw.math.Chebyshev1Function2D`
                Polynomial with distortion.

            Returns
            -------
            distortion : `numpy.ndarray` of `float`, shape ``(numSamples,numSamples)``
                Image of the distortion.
            """
            params = np.array(poly.getParameters())
            params[:3] = 0.0
            distortion = type(poly)(params, poly.getXYRange())
            return evaluatePolynomial(distortion, xModel, yModel).reshape(numSamples, numSamples)

        xDistortion = getDistortion(distortion.getXDistortion())
        yDistortion = getDistortion(distortion.getYDistortion())

        xObs, yObs = lines.xBase[select], lines.yBase[select]
        xObsNorm, yObsNorm = calculateNorm(xObs, yObs)

        def removeLinear(values, poly):
            params = np.array(poly.getParameters())
            params[3:] = 0.0
            linear = type(poly)(params, poly.getXYRange())
            return values - evaluatePolynomial(linear, xObs, yObs)

        # For the observed positions, we need to remove the linear part of the distortion and the
        # affine transformation for the right CCD.
        xObs = removeLinear(lines.x[select], distortion.getXDistortion())
        yObs = removeLinear(lines.y[select], distortion.getYDistortion())

        onRightCcd = distortion.getOnRightCcd(lines.xBase[select])
        rightCcd = evaluateAffineTransform(distortion.getRightCcd(), xObs[onRightCcd], yObs[onRightCcd])
        xObs[onRightCcd] -= rightCcd[0]
        yObs[onRightCcd] -= rightCcd[1]

        fig, axes = plt.subplots(ncols=2, nrows=2, sharex=True, sharey=True)
        for ax, image, values, dim in zip(axes, (xDistortion, yDistortion), (xObs, yObs), ("x", "y")):
            norm = Normalize()
            norm.autoscale(image)
            ax[0].imshow(image, cmap=cmap, norm=norm, origin="lower", extent=(0, 1, 0, 1))
            ax[0].set_xticks((0, 1))
            ax[0].set_yticks((0, 1))
            ax[0].set_title(f"Model {dim}")
            ax[1].scatter(xObsNorm, yObsNorm, marker=".", alpha=0.2, color=cmap(norm(values)))
            ax[1].set_title(f"Observed {dim}")
            ax[1].set_aspect("equal")
            addColorbar(fig, ax[0], cmap, norm, f"{dim} distortion (pixels)")
            addColorbar(fig, ax[1], cmap, norm, f"{dim} distortion (pixels)")

        axes[0][0].set_ylabel("Normalized y (wavelength)")
        axes[1][0].set_ylabel("Normalized y (wavelength)")
        axes[1][0].set_xlabel("Normalized x (fiberId)")
        axes[1][1].set_xlabel("Normalized x (fiberId)")

        fig.tight_layout()
        fig.suptitle("Distortion field")
        plt.show()

    def plotResiduals(self, lines, dx, dy, used, reserved, dispersion):
        """Plot fit residuals

        We plot the x and y residuals as a function of fiberId,wavelength

        Parameters
        ----------
        lines : `pfs.drp.stella.ArcLineResidualsSet`
            Arc line measurement residuals (w.r.t. base detectorMap).
        dx, dy : `numpy.ndarray` of `float`, shape ``(N,)``
            Residuals in x,y for each line.
        used : `numpy.ndarray` of `bool`
            Flags indicating which of the ``lines`` were used in the fit.
        reserved : `numpy.ndarray` of `bool`
            Flags indicating which of the ``lines`` were reserved from the fit.
        dispersion : `float`
            Wavelength dispersion (nm/pixel).
        """
        import matplotlib.pyplot as plt
        import matplotlib.cm
        from matplotlib.colors import Normalize
        from pfs.drp.stella.utils.display import addColorbar

        good = self.getGoodLines(lines, dispersion) & np.isfinite(dx) & np.isfinite(dy)

        fig, axes = plt.subplots(ncols=2, nrows=2)

        notTrace = lines.description != "Trace"
        fiberId = sorted(set(lines.fiberId[good]))
        numFibers = len(fiberId)
        spatialMedian = np.full(numFibers, np.nan, dtype=float)
        spectralMedian = np.full(numFibers, np.nan, dtype=float)
        spatialRms = np.full(numFibers, np.nan, dtype=float)
        spectralRms = np.full(numFibers, np.nan, dtype=float)
        for ii, ff in enumerate(fiberId):
            choose = good & (lines.fiberId == ff)
            spatialMedian[ii] = np.median(dx[choose])
            spectralMedian[ii] = np.median(dy[choose & notTrace])
            spatialRms[ii] = robustRms(dx[choose])
            spectralRms[ii] = robustRms(dy[choose & notTrace])

        axes[0][0].scatter(fiberId, spatialMedian, marker=".", color="b", label="dx")
        axes[0][0].scatter(fiberId, spectralMedian, marker=".", color="r", label="dy")
        axes[0][0].legend()
        axes[0][0].set_xlabel("fiberId")
        axes[0][0].set_ylabel("Median residual (pixels)")
        axes[0][0].set_title("Median fiber residuals")

        axes[0][1].scatter(fiberId, spatialRms, marker=".", color="b", label="dx")
        axes[0][1].scatter(fiberId, spectralRms, marker=".", color="r", label="dy")
        axes[0][1].legend()
        axes[0][1].set_xlabel("fiberId")
        axes[0][1].set_ylabel("RMS residual (pixels)")
        axes[0][1].set_title("RMS fiber residuals")

        counts = Counter(lines.wavelength[good & notTrace])
        threshold = 0.7*numFibers
        wavelengths = [wl for wl, count in counts.items() if count > threshold]
        numLines = len(wavelengths)

        spatialMedian = np.full(numLines, np.nan, dtype=float)
        spectralMedian = np.full(numLines, np.nan, dtype=float)
        spatialRms = np.full(numLines, np.nan, dtype=float)
        spectralRms = np.full(numLines, np.nan, dtype=float)
        for ii, wl in enumerate(wavelengths):
            choose = good & (lines.wavelength == wl)
            spatialMedian[ii] = np.median(dx[choose])
            spectralMedian[ii] = np.median(dy[choose])
            spatialRms[ii] = robustRms(dx[choose])
            spectralRms[ii] = robustRms(dy[choose])

        axes[1][0].scatter(wavelengths, spatialMedian, marker=".", color="b", label="dx")
        axes[1][0].scatter(wavelengths, spectralMedian, marker=".", color="r", label="dy")
        axes[1][0].legend()
        axes[1][0].set_xlabel("Wavelength (nm)")
        axes[1][0].set_ylabel("Median residual (pixels)")
        axes[1][0].set_xlim(lines.wavelength.min(), lines.wavelength.max())
        axes[1][0].set_title("Median line residuals")

        axes[1][1].scatter(wavelengths, spatialRms, marker=".", color="b", label="dx")
        axes[1][1].scatter(wavelengths, spectralRms, marker=".", color="r", label="dy")
        axes[1][1].legend()
        axes[1][1].set_xlabel("Wavelength (nm)")
        axes[1][1].set_ylabel("RMS residual (pixels)")
        axes[1][1].set_xlim(lines.wavelength.min(), lines.wavelength.max())
        axes[1][1].set_title("RMS line residuals")

        fig.tight_layout()

        def calculateNormalization(values, nSigma=4.0):
            """Calculate normalization to apply to values

            We generate a normalisation from median +/- nSigma*sigma, where
            sigma is estimated from the IQR.

            Parameters
            ----------
            values : array_like
                Values from which to calculate normalization.
            nSigma : `float`, optional
                Number of sigma either side of the median for range.

            Returns
            -------
            norm : `matplotlib.colors.Normalize`
                Normalization to apply to values.
            """
            lq, median, uq = np.percentile(values[np.isfinite(values)], (25.0, 50.0, 75.0))
            sigma = 0.741*(uq - lq)
            return Normalize(median - nSigma*sigma, median + nSigma*sigma)

        cmap = matplotlib.cm.rainbow
        fig, axes = plt.subplots(nrows=2, ncols=3, sharex=True, sharey=True)

        isTrace = lines.description == "Trace"

        for ax, select, label in zip(
            axes.T,
            [(used & ~reserved), reserved, (good & ~used & ~reserved)],
            ["Used", "Reserved", "Rejected"],
        ):
            ax[0].set_title(label)
            select &= ~isTrace
            if not np.any(select):
                continue
            xNorm = calculateNormalization(dx[select])
            yNorm = calculateNormalization(dy[select])
            ax[0].scatter(lines.fiberId[select], lines.wavelength[select], marker=".", alpha=0.2,
                          color=cmap(xNorm(dx[select])))
            ax[1].scatter(lines.fiberId[select], lines.wavelength[select], marker=".", alpha=0.2,
                          color=cmap(yNorm(dy[select])))
            addColorbar(fig, ax[0], cmap, xNorm, "x residual (pixels)")
            addColorbar(fig, ax[1], cmap, yNorm, "y residual (pixels)")

        for ax in axes[1, :]:
            ax.set_xlabel("fiberId")
        for ax in axes[:, 0]:
            ax.set_ylabel("Wavelength (nm)")

        fig.tight_layout()
        fig.suptitle("Line residuals")

        if np.any(isTrace):
            fig, axes = plt.subplots(nrows=1, ncols=3, sharey=True)
            fiberId = set(lines.fiberId[isTrace])
            fiberNorm = Normalize(lines.fiberId.min(), lines.fiberId.max())
            residNorm = calculateNormalization(dx[isTrace & used])
            for ff in fiberId:
                select = isTrace & good & used & ~reserved & (lines.fiberId == ff)
                rejected = isTrace & good & ~used & ~reserved & (lines.fiberId == ff)
                with np.errstate(invalid="ignore"):
                    axes[0].scatter(lines.xOrig[select], lines.yOrig[select], marker=".",
                                    color=cmap(residNorm(dx[select])))
                    if np.any(rejected):
                        axes[1].scatter(lines.xOrig[rejected], lines.yOrig[rejected], marker=".",
                                        color=cmap(residNorm(dx[rejected])))
                axes[2].scatter(
                    dx[select], lines.yOrig[select], marker=".", color=cmap(fiberNorm(ff)), alpha=0.2
                )
            addColorbar(fig, axes[0], cmap, residNorm, "x residual (pixels)")
            addColorbar(fig, axes[1], cmap, residNorm, "x residual (pixels)")
            addColorbar(fig, axes[2], cmap, fiberNorm, "fiberId")
            axes[0].set_xlabel("Column (pixels)")
            axes[0].set_ylabel("Row (pixels)")
            axes[0].set_title("Used")
            axes[1].set_xlim(axes[0].get_xlim())
            axes[1].set_ylim(axes[0].get_ylim())
            axes[1].set_xlabel("Column (pixels)")
            axes[1].set_ylabel("Row (pixels)")
            axes[1].set_title("Rejected")
            axes[2].set_xlabel("x residual (pixels)")
            axes[2].set_ylabel("Row (pixels)")
            axes[2].set_title("Residuals")
            fig.tight_layout()
            fig.suptitle("Trace residuals")

        plt.show()

    def plotWavelengthResiduals(self, detectorMap, lines, used, reserved):
        """Plot wavelength residuals

        We plot wavelength residuals as a function of row for a uniform
        selection of fibers.

        The number of rows and columns (and therefore the number of fibers) is
        controlled by ``wlResidRows`` and ``wlResidCols`` debug parameters.

        Parameters
        ----------
        detectorMap : `pfs.drp.stella.DetectorMap`
            Mapping of fiberId,wavelength to x,y.
        lines : `pfs.drp.stella.ArcLineSet`
            Measured line positions.
        used : `numpy.ndarray` of `bool`
            Boolean array indicating which lines were used in the fit.
        reserved : `numpy.ndarray` of `bool`
            Boolean array indicating which lines were reserved from the fit.
        """
        import matplotlib.pyplot as plt
        from matplotlib.font_manager import FontProperties

        notTrace = lines.description != "Trace"
        lines = lines[notTrace]  # Only want lines with wavelengths
        used = used[notTrace]
        reserved = reserved[notTrace]

        fiberId = np.array(list(sorted(set(lines.fiberId))))
        numFibers = len(fiberId)

        numCols = self.debugInfo.wlResidCols or 2
        numRows = self.debugInfo.wlResidRows or 3
        numPlots = min(numCols*numRows, numFibers)

        indices = np.linspace(0, numFibers, numPlots, False, dtype=int)
        rejected = self.getGoodLines(lines, detectorMap.getDispersionAtCenter()) & ~used & ~reserved

        fig, axes = plt.subplots(nrows=numRows, ncols=numCols, sharex=True, sharey=True,
                                 gridspec_kw=dict(wspace=0.0, hspace=0.0))
        for ax, index in zip(axes.flatten(), indices):
            ff = fiberId[index]
            select = (lines.fiberId == ff) & (lines.description != "Trace")

            for group, color, label in zip((used, rejected, reserved),
                                           ("k", "r", "b"),
                                           ("Used", "Rejected", "Reserved")):
                subset = select & group
                if not np.any(subset):
                    continue
                wlActual = lines.wavelength[subset]
                wlFit = detectorMap.findWavelength(ff, lines.y[subset])
                residual = wlFit - wlActual

                ax.scatter(lines.y[subset], residual, color=color, marker=".", label=label, alpha=0.5)
            ax.text(0.05, 0.8, f"fiberId={ff}", ha="left", transform=ax.transAxes)
            ax.axhline(0, ls=':', color='black')

        font = FontProperties()
        font.set_size('xx-small')

        legend = axes.flatten()[0].legend(prop=font)
        for lh in legend.legend_handles:
            lh.set_alpha(1)
        fig.supxlabel("Row (pixels)")
        fig.supylabel("Wavelength residual (nm)")

        fig.suptitle("Wavelength residuals")
        plt.show()
