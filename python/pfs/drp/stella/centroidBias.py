import warnings
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import scipy.interpolate

import lsst.afw.math as afwMath
from lsst.afw.detection import Psf
from lsst.afw.image import ExposureF, MaskedImageF, PARENT
from lsst.afw.table import SourceCatalog, SourceTable
from lsst.geom import Box2D, Box2I, Extent2I, Point2D, Point2I
from lsst.meas.base import SdssCentroidAlgorithm, SdssCentroidControl
from lsst.pipe.base import Struct

from .convolvedPsf import ConvolvedPsf, correlateWithKernel
from .DetectorMapContinued import DetectorMap
from .images import calculateCentroid
from .makeFootprint import makeFootprint
from .traces import TracePeak, centroidPeak
from .utils.psf import CENTROID_FWHM, fwhmToSigma, makeGaussianPsf

__all__ = (
    "calculatePeakToCentroidBias",
    "calculatePsfPeakOffsets",
    "makeFiberRowGrid",
    "TracePeakCorrection",
)


def calculatePeakToCentroidBias(
    psf: Psf,
    x: np.ndarray,
    y: np.ndarray,
    kernel: Optional[afwMath.Kernel] = None,
    footprintHeight: int = 11,
    footprintWidth: float = 3.0,
    centroidControl: Optional[SdssCentroidControl] = None,
    allowSubPixels: bool = True,
    centroidPsf: Optional[Psf] = None,
    peakSearch: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Calculate the peak-to-centroid bias of a PSF at nominated positions

    ``SdssCentroidAlgorithm`` (as used throughout this package, e.g. by
    `pfs.drp.stella.centroidLines.CentroidLinesTask`) estimates a source's
    position from a local quadratic/quartic fit to the *peak* of its (PSF-
    smoothed) image. That estimate is largely insensitive to broad,
    asymmetric structure in the PSF's wings, unlike the image's true
    flux-weighted first moment (its "centroid" in the photometric sense).
    For a realistic, non-Gaussian, spatially-varying PSF the two can differ
    by a non-negligible amount; this function quantifies that difference
    ("bias") at a set of nominated positions, for diagnostic use (e.g.
    deciding whether it needs to be corrected for in astrometric fitting).

    Parameters
    ----------
    psf : `lsst.afw.detection.Psf`
        Point-spread function to evaluate.
    x, y : `numpy.ndarray`
        Nominated positions (pixels) at which to calculate the bias.
    kernel : `lsst.afw.math.Kernel`, optional
        Spatially varying PSF-matching kernel (e.g. `PsfMatchTask.run`'s
        ``psfMatchingKernel``) to apply to the realized PSF image before
        measuring the bias, for characterizing the bias as it would appear
        after convolution rather than for the bare PSF. The kernel is
        realized at each nominated position. It need not be
        flux-normalized: a uniform flux rescaling cannot shift a centroid or
        peak position, so it does not affect the bias.

        The kernel must map ``psf`` onto the PSF of interest, and is applied
        as `lsst.afw.math.convolve` applies it (which is a correlation: a
        kernel with a first moment of ``+dx`` shifts the image by ``-dx``).
        So, for a `PsfMatchTask` kernel, the exposure whose PSF is ``psf``
        must have been the ``source`` and the exposure of interest the
        ``target``.
    footprintHeight : `int`
        Half-height (pixels) of the footprint built around each position's
        peak; see `pfs.drp.stella.makeFootprint.makeFootprint`. Matches
        `pfs.drp.stella.centroidLines.CentroidLinesConfig`'s default, for
        consistency with the real measurement pipeline.
    footprintWidth : `float`
        Half-width (pixels) of the footprint; see ``footprintHeight``.
    centroidControl : `lsst.meas.base.SdssCentroidControl`, optional
        Configuration for the centroid algorithm. Defaults to
        ``SdssCentroidControl()`` with ``binmax=1``, matching
        `pfs.drp.stella.centroidLines.CentroidLinesConfig`'s default.
    allowSubPixels : `bool`
        If ``True``, the PSF is realized at the input ``x`` and ``y``
        positions, including their sub-pixel phase. ``SdssCentroid``'s
        peak estimate depends on the sub-pixel phase, so this is required
        to reproduce the measurement of real lines. If ``False``, the
        positions are rounded to the nearest integer.
    centroidPsf : `lsst.afw.detection.Psf`, optional
        PSF to attach to the working exposure, which ``SdssCentroid`` uses
        as its smoothing (matched-filter) kernel. This should be the PSF
        used when measuring the real lines, which is not necessarily
        ``psf``: `pfs.drp.stella.centroidLines.CentroidLinesTask` always
        measures with a Gaussian PSF with a FWHM of
        `CentroidLinesConfig.fwhm`. Defaults to that Gaussian (FWHM of
        `pfs.drp.stella.utils.psf.CENTROID_FWHM`).
    peakSearch : `int`
        Half-size (pixels) of the box within which to find the peak pixel of
        the realized (and possibly convolved) PSF, used as ``SdssCentroid``'s
        starting point. The box is centered on the (convolved) PSF's
        centroid, not the nominated position, because the kernel can shift
        the PSF by more than ``peakSearch`` (e.g., a kernel that includes a
        large offset). This corresponds to `CentroidLinesTask` searching
        about the expected position of a line, which already includes the
        shift.

    Returns
    -------
    xBias, yBias : `numpy.ndarray`
        Bias (peak-based position minus flux-weighted centroid position),
        one pair of values per nominated position, in pixels. These are NaN
        where the (convolved) PSF's centroid is not finite or lies outside
        its realization (e.g., where the kernel sums to almost zero).

    Notes
    -----
    The peak-based position is measured with the real
    `lsst.meas.base.SdssCentroidAlgorithm`, via a real
    `~pfs.drp.stella.makeFootprint.makeFootprint`-built footprint (*not*
    `pfs.drp.stella.centroidImage.centroidExposure`, which builds a bare,
    zero-area ``Footprint`` that always trips ``doFootprintCheck`` and
    silently resets the result back to the peak guess).

    `makeFootprint` assumes its input image's ``XY0`` is ``(0, 0)`` -- it
    indexes rows by the *absolute* pixel coordinate, with no offset
    correction. Separately, `SdssCentroidAlgorithm.measure` queries ``psf``
    internally (for its local smoothing kernel) using whatever absolute
    position it is given, so for a spatially-varying ``psf`` the working
    image must use the same global coordinate system ``psf`` is defined
    against, or the wrong part of the model would be evaluated. Both
    constraints are satisfied at once by using a single working image with
    ``XY0=(0, 0)`` that is large enough to directly contain the nominated
    positions, rather than, say, a small image re-centered on each position
    in turn.

    A nominated position close to ``x=0`` or ``y=0`` may have its PSF
    realization extend past the working image's edge; the overlapping part
    is used consistently for both the peak and centroid measurements (the
    same truncation a real source near a detector edge would suffer), so
    the bias is still meaningful, if based on less information.
    """
    offsets = _measurePsfPeaks(
        psf,
        x,
        y,
        kernel=kernel,
        footprintHeight=footprintHeight,
        footprintWidth=footprintWidth,
        centroidControl=centroidControl,
        allowSubPixels=allowSubPixels,
        centroidPsf=centroidPsf,
        peakSearch=peakSearch,
        doTrace=False,
    )
    return offsets.xLineBias, offsets.yLineBias


def calculatePsfPeakOffsets(
    psf: Psf,
    x: np.ndarray,
    y: np.ndarray,
    kernel: Optional[afwMath.Kernel] = None,
    footprintHeight: int = 11,
    footprintWidth: float = 3.0,
    centroidControl: Optional[SdssCentroidControl] = None,
    allowSubPixels: bool = True,
    centroidPsf: Optional[Psf] = None,
    peakSearch: int = 2,
    traceFwhm: float = CENTROID_FWHM,
    traceExtent: float = 3.0,
    traceAmpAst4: float = 1.33,
) -> Struct:
    """Calculate the offsets of the line and trace peaks from the centroid

    The arc-line centroider (`pfs.drp.stella.centroidLines.CentroidLinesTask`)
    measures the peak of the 2D image of a line, after smoothing in 2D. The
    trace centroider (`pfs.drp.stella.centroidTraces.CentroidTracesTask`)
    measures the peak of a single row of a continuum (i.e., the PSF summed
    over y), after smoothing in x only (``pfs.drp.stella.traces.centroidPeak``).
    When the PSF's asymmetry in x varies with y, the two peaks differ, and the
    difference varies over the detector with the PSF. Because detectorMaps
    are referenced to the line peaks, trace positions need to be corrected
    by ``traceToLineX`` (line peak minus trace peak) before being combined
    with line positions.

    The trace peak is measured on the y-collapsed realization of the PSF at
    each position. This neglects the slope of the trace (the PSFs of a
    continuum at neighboring rows are offset in x by the slope), the
    variation of the PSF over its own height, and the light of neighboring
    fibers.

    Parameters
    ----------
    psf : `lsst.afw.detection.Psf`
        Point-spread function to evaluate.
    x, y : `numpy.ndarray`
        Nominated positions (pixels) at which to calculate the offsets.
    kernel : `lsst.afw.math.Kernel`, optional
        Spatially varying PSF-matching kernel to apply to the realized PSF;
        see `calculatePeakToCentroidBias`.
    footprintHeight, footprintWidth, centroidControl, allowSubPixels, \
    centroidPsf, peakSearch
        Parameters for measuring the line peak; see
        `calculatePeakToCentroidBias`.
    traceFwhm : `float`
        FWHM (pixels) of the Gaussian used to smooth the trace in x; should
        match `pfs.drp.stella.centroidTraces.CentroidTracesConfig.fwhmCol`.
    traceExtent : `float`
        Extent of the trace smoothing kernel, relative to its sigma; matches
        the default of ``pfs.drp.stella.traces.centroidPeak``.
    traceAmpAst4 : `float`
        Amplitude of the quartic correction for the trace peak; matches the
        default of ``pfs.drp.stella.traces.centroidPeak``.

    Returns
    -------
    xLineBias, yLineBias : `numpy.ndarray` of `float`
        Line peak minus centroid (pixels).
    xTraceBias : `numpy.ndarray` of `float`
        Trace peak minus centroid in x (pixels).
    traceToLineX : `numpy.ndarray` of `float`
        Line peak minus trace peak in x (pixels): the correction to add to a
        trace position to put it in the frame of the line peaks.
    xCentroid, yCentroid : `numpy.ndarray` of `float`
        Centroid (flux-weighted first moment) of the realized PSF (pixels).

    Values are NaN where they could not be measured.
    """
    offsets = _measurePsfPeaks(
        psf,
        x,
        y,
        kernel=kernel,
        footprintHeight=footprintHeight,
        footprintWidth=footprintWidth,
        centroidControl=centroidControl,
        allowSubPixels=allowSubPixels,
        centroidPsf=centroidPsf,
        peakSearch=peakSearch,
        doTrace=True,
        traceSigma=fwhmToSigma(traceFwhm),
        traceExtent=traceExtent,
        traceAmpAst4=traceAmpAst4,
    )
    offsets.traceToLineX = offsets.xLineBias - offsets.xTraceBias
    return offsets


def _realizePsf(psf: Psf, xPos: float, yPos: float, kernel: Optional[afwMath.Kernel] = None):
    """Realize the PSF at a position, optionally convolved by a kernel

    Parameters
    ----------
    psf : `lsst.afw.detection.Psf`
        Point-spread function to evaluate.
    xPos, yPos : `float`
        Position at which to realize the PSF.
    kernel : `lsst.afw.math.Kernel`, optional
        Kernel to apply (as a correlation, following `lsst.afw.math.convolve`).

    Returns
    -------
    model : `lsst.afw.image.Image`
        Realized PSF, in the parent frame.
    """
    model = psf.computeImage(Point2D(xPos, yPos))
    if kernel is None:
        return model
    # Use the "full" correlation, so it doesn't truncate the model, which would bias its centroid (the
    # kernel's first moment is calculated over the full kernel).
    return correlateWithKernel(model, kernel, Point2D(xPos, yPos))


def _measureTracePeak(
    model,
    xStart: float,
    peakSearch: int,
    sigma: float,
    extent: float,
    ampAst4: float,
) -> float:
    """Measure the trace peak of a realized PSF

    The PSF is collapsed in y to a single row, and the peak of that row is
    measured with ``pfs.drp.stella.traces.centroidPeak``, as
    `pfs.drp.stella.centroidTraces.CentroidTracesTask` does for a row of a
    continuum.

    Parameters
    ----------
    model : `lsst.afw.image.Image`
        Realized PSF, in the parent frame.
    xStart : `float`
        Position (parent frame) about which to search for the peak pixel.
    peakSearch : `int`
        Half-size (pixels) of the search for the peak pixel.
    sigma : `float`
        Gaussian sigma (pixels) for smoothing in x.
    extent : `float`
        Extent of the smoothing kernel, relative to ``sigma``.
    ampAst4 : `float`
        Amplitude of the quartic correction.

    Returns
    -------
    xPeak : `float`
        Trace peak position (parent frame), or NaN if it couldn't be measured.
    """
    row = model.array.astype(float).sum(axis=0)
    # Pad with zeros, so the smoothing isn't truncated by the edge of the realization
    padding = int(sigma * extent + 0.5) + 2
    width = len(row) + 2 * padding
    image = MaskedImageF(width, 1)
    image.image.array[0, padding : padding + len(row)] = row
    image.variance.array[:] = 1.0  # arbitrary, finite: feeds only the (unused) error estimate
    image.mask.array[:] = 0
    offset = model.getBBox().getMinX() - padding  # parent = local + offset

    center = int(round(xStart)) - offset
    low = max(0, center - peakSearch)
    high = min(width - 1, center + peakSearch)
    if high < low:
        return np.nan
    start = low + int(np.argmax(image.image.array[0, low : high + 1]))
    peak = TracePeak(0, 0, float(start), width - 1)
    centroidPeak(peak, image, sigma, 0, extent, ampAst4)
    return peak.peak + offset


def _measurePsfPeaks(
    psf: Psf,
    x: np.ndarray,
    y: np.ndarray,
    kernel: Optional[afwMath.Kernel] = None,
    footprintHeight: int = 11,
    footprintWidth: float = 3.0,
    centroidControl: Optional[SdssCentroidControl] = None,
    allowSubPixels: bool = True,
    centroidPsf: Optional[Psf] = None,
    peakSearch: int = 2,
    doTrace: bool = False,
    traceSigma: float = fwhmToSigma(CENTROID_FWHM),
    traceExtent: float = 3.0,
    traceAmpAst4: float = 1.33,
) -> Struct:
    """Measure the line (and, optionally, trace) peaks of a realized PSF

    This is the implementation of `calculatePeakToCentroidBias` and
    `calculatePsfPeakOffsets`; see those for details of the parameters.

    Returns
    -------
    xLineBias, yLineBias : `numpy.ndarray` of `float`
        Line peak minus centroid (pixels).
    xTraceBias : `numpy.ndarray` of `float`
        Trace peak minus centroid in x (pixels); all NaN unless ``doTrace``.
    xCentroid, yCentroid : `numpy.ndarray` of `float`
        Centroid of the realized PSF (pixels).
    """
    if len(x) != len(y):
        raise ValueError(f"x and y must have the same length; got {len(x)} and {len(y)}")
    numPoints = len(x)
    result = Struct(
        xLineBias=np.full(numPoints, np.nan),
        yLineBias=np.full(numPoints, np.nan),
        xTraceBias=np.full(numPoints, np.nan),
        xCentroid=np.full(numPoints, np.nan),
        yCentroid=np.full(numPoints, np.nan),
    )
    if numPoints == 0:
        return result
    good = np.isfinite(x) & np.isfinite(y)
    if not np.any(good):
        return result

    if kernel is not None and not isinstance(kernel, afwMath.Kernel):
        raise TypeError(f"kernel must be an lsst.afw.math.Kernel; got {type(kernel)}")

    if centroidControl is None:
        centroidControl = SdssCentroidControl()
        centroidControl.binmax = 1

    schema = SourceTable.makeMinimalSchema()
    centroidAlgorithm = SdssCentroidAlgorithm(centroidControl, "centroid", schema)
    schema.getAliasMap().set("slot_Centroid", "centroid")

    # Margin (beyond the PSF's own kernel footprint) that SdssCentroidAlgorithm's internal
    # smoothing needs around each position; estimated once, from the first good position, on the
    # assumption that the PSF's kernel footprint size does not vary drastically across the field.
    first = int(np.argmax(good))
    stampBBox = psf.computeImage(Point2D(float(x[first]), float(y[first]))).getBBox()
    margin = max(stampBBox.getWidth(), stampBBox.getHeight())  # one more full kernel-width of padding
    if kernel is not None:
        margin += max(kernel.getWidth(), kernel.getHeight()) // 2

    if centroidPsf is None:
        # Matches CentroidLinesTask's default
        centroidPsf = makeGaussianPsf(CENTROID_FWHM, 4.0)

    workingBBox = Box2I(
        Point2I(0, 0),
        Extent2I(int(np.ceil(np.max(x[good]))) + margin + 1, int(np.ceil(np.max(y[good]))) + margin + 1),
    )
    working = MaskedImageF(workingBBox)
    working.variance.array[:] = 1.0  # arbitrary, finite: feeds only SdssCentroid's (unused) error estimate
    exposure = ExposureF(working)
    exposure.setPsf(centroidPsf)

    for index, (xPos, yPos, gg) in enumerate(zip(x, y, good)):
        if not gg:
            continue
        xPos, yPos = (float(xPos), float(yPos)) if allowSubPixels else (round(xPos), round(yPos))
        model = _realizePsf(psf, xPos, yPos, kernel)

        # A position close to the working image's edge may have its PSF realization extend past
        # it; crop to the overlap so both measurements below see consistent (if incomplete) data.
        modelBBox = model.getBBox()
        overlap = Box2I(modelBBox)
        overlap.clip(workingBBox)
        if overlap.isEmpty():
            continue  # Nothing to measure (and an empty subimage raises)
        croppedModel = model[overlap, PARENT] if overlap != modelBBox else model

        centroid = calculateCentroid(croppedModel)
        if not np.isfinite(centroid.x) or not np.isfinite(centroid.y):
            continue  # e.g., kernel sums to zero here
        if not Box2D(modelBBox).contains(Point2D(centroid.x, centroid.y)):
            continue  # e.g., kernel sum is close to zero, so the centroid is meaningless
        result.xCentroid[index] = centroid.x
        result.yCentroid[index] = centroid.y

        paddedBBox = Box2I(modelBBox)
        paddedBBox.grow(margin)
        paddedBBox.clip(workingBBox)
        working.image[paddedBBox, PARENT].array[:] = 0.0
        working.image[overlap, PARENT].array[:] = croppedModel.array

        # Start SdssCentroid from the peak pixel (as CentroidLinesTask does, via findPeak). The kernel
        # may have shifted the PSF away from the nominated position, by more than peakSearch, so we
        # search about the centroid.
        searchBBox = Box2I(
            Point2I(int(round(centroid.x)) - peakSearch, int(round(centroid.y)) - peakSearch),
            Extent2I(2 * peakSearch + 1, 2 * peakSearch + 1),
        )
        searchBBox.clip(workingBBox)
        searchArray = working.image[searchBBox, PARENT].array
        yIndex, xIndex = np.unravel_index(np.argmax(searchArray), searchArray.shape)
        xPeak, yPeak = searchBBox.getMinX() + int(xIndex), searchBBox.getMinY() + int(yIndex)

        catalog = SourceCatalog(schema)
        source = catalog.addNew()
        source.setFootprint(
            makeFootprint(working.image, Point2I(xPeak, yPeak), footprintHeight, footprintWidth)
        )
        centroidAlgorithm.measure(source, exposure)

        # On failure, SdssCentroid falls back to the peak pixel, which isn't a measurement of the bias
        if not source["centroid_flag"]:
            result.xLineBias[index] = source["centroid_x"] - centroid.x
            result.yLineBias[index] = source["centroid_y"] - centroid.y

        if doTrace:
            xTrace = _measureTracePeak(
                croppedModel, centroid.x, peakSearch, traceSigma, traceExtent, traceAmpAst4
            )
            result.xTraceBias[index] = xTrace - centroid.x

    return result


def makeFiberRowGrid(
    detectorMap: DetectorMap,
    numFibers: int,
    numRows: int,
    margin: int,
    fiberId: Optional[np.ndarray] = None,
    roundRows: bool = False,
) -> Struct:
    """Make a grid of fibers and rows covering the detector

    Parameters
    ----------
    detectorMap : `pfs.drp.stella.DetectorMap`
        Mapping from fiberId,wavelength to x,y.
    numFibers : `int`
        Maximum number of fibers in the grid. The fibers are evenly spaced in
        index, and include the first and last.
    numRows : `int`
        Number of rows in the grid.
    margin : `int`
        Margin (pixels) from the top and bottom of the detector.
    fiberId : `numpy.ndarray` of `int`, optional
        Fibers from which to select (sorted). Defaults to all fibers in the
        ``detectorMap``.
    roundRows : `bool`, optional
        Round the rows to integers (removing duplicates)?

    Returns
    -------
    fiberId : `numpy.ndarray` of `int`, shape ``(F,)``
        Fibers in the grid.
    rows : `numpy.ndarray` of `float`, shape ``(R,)``
        Rows in the grid.
    xx : `numpy.ndarray` of `float`, shape ``(F, R)``
        Trace position of each fiber at each row. NaN where the trace is
        off the detector.
    """
    allFiberId = np.sort(np.asarray(detectorMap.fiberId if fiberId is None else fiberId, dtype=np.int32))
    numFibers = min(numFibers, len(allFiberId))
    fiberIndices = np.unique(np.linspace(0, len(allFiberId) - 1, numFibers).round().astype(int))
    gridFiberId = allFiberId[fiberIndices]
    bbox = detectorMap.bbox
    rows = np.linspace(bbox.getMinY() + margin, bbox.getMaxY() - margin, numRows)
    if roundRows:
        rows = np.unique(np.round(rows))
    fiberGrid, rowGrid = np.meshgrid(gridFiberId, rows, indexing="ij")
    xx = detectorMap.getXCenter(fiberGrid.flatten(), rowGrid.flatten().astype(float)).reshape(fiberGrid.shape)
    with np.errstate(invalid="ignore"):
        xx[~((xx >= bbox.getMinX()) & (xx <= bbox.getMaxX()))] = np.nan
    return Struct(fiberId=gridFiberId, rows=rows, xx=xx)


def getPsfCandidateRowRange(psf: Psf) -> Optional[Tuple[float, float]]:
    """Get the range of rows covered by the PSF model's candidates

    Beyond this range, the PSF model is extrapolated, and may not be reliable.

    Parameters
    ----------
    psf : `lsst.afw.detection.Psf`
        Point-spread function model. Only a `PiffPsf` (possibly wrapped in a
        `ConvolvedPsf`) records the positions of its candidates.

    Returns
    -------
    rowRange : `tuple` of two `float`, or `None`
        Minimum and maximum row of the candidates, or `None` if unknown.
    """
    if isinstance(psf, ConvolvedPsf):
        psf = psf.psf
    stars = getattr(getattr(psf, "_piffResult", None), "stars", None)
    if not stars:
        return None
    rows = np.array([star.image_pos.y for star in stars])
    return float(rows.min()), float(rows.max())


def measurePsfCoreNegativity(
    psf: Psf, x: np.ndarray, y: np.ndarray, halfWidth: int = 3
) -> np.ndarray:
    """Measure the most negative pixel in the core of the PSF model

    A physical PSF has no significantly negative pixels in its core; a PSF
    model with them is not reliable (e.g., where it is extrapolated or poorly
    constrained).

    Parameters
    ----------
    psf : `lsst.afw.detection.Psf`
        Point-spread function model.
    x, y : `numpy.ndarray` of `float`
        Positions at which to evaluate the PSF. Non-finite positions give
        NaN.
    halfWidth : `int`
        Half-width of the core box (pixels).

    Returns
    -------
    negativity : `numpy.ndarray` of `float`
        Minimum pixel value in the core, relative to the maximum value of the
        PSF image. Values below zero indicate negative pixels.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    result = np.full(x.shape, np.nan)
    for index in zip(*np.nonzero(np.isfinite(x) & np.isfinite(y))):
        image = psf.computeKernelImage(Point2D(x[index], y[index])).array
        center = Point2I(image.shape[1] // 2, image.shape[0] // 2)
        core = image[
            max(center.getY() - halfWidth, 0) : center.getY() + halfWidth + 1,
            max(center.getX() - halfWidth, 0) : center.getX() + halfWidth + 1,
        ]
        result[index] = core.min() / image.max()
    return result


@dataclass
class TracePeakCorrection:
    """Correction to trace positions for the difference from the line peaks

    The correction (line peak minus trace peak, in x) is calculated from a PSF
    model on a grid of fibers and rows (see `calculatePsfPeakOffsets`), and
    interpolated: cubic spline in row, linear in fiberId. Outside the grid,
    the value at the nearest edge of the grid is used.

    Parameters
    ----------
    fiberId : `numpy.ndarray` of `int`, shape ``(F,)``
        Fibers in the grid (sorted).
    rows : `numpy.ndarray` of `float`, shape ``(R,)``
        Rows in the grid (sorted).
    dx : `numpy.ndarray` of `float`, shape ``(F, R)``
        Correction (pixels) to add to trace positions: line peak minus trace
        peak. May contain NaNs, which are filled by interpolation.
    numInvalid : `int`
        Number of grid points (on the detector) rejected as unreliable.
    """

    fiberId: np.ndarray
    rows: np.ndarray
    dx: np.ndarray
    numInvalid: int = 0

    def __post_init__(self):
        self.fiberId = np.asarray(self.fiberId, dtype=int)
        self.rows = np.asarray(self.rows, dtype=float)
        self.dx = np.asarray(self.dx, dtype=float)
        if self.dx.shape != (len(self.fiberId), len(self.rows)):
            raise ValueError(
                f"Shape mismatch: dx is {self.dx.shape}; expected ({len(self.fiberId)}, {len(self.rows)})"
            )
        if len(self.rows) < 4:
            raise ValueError(f"Need at least 4 rows for cubic interpolation; got {len(self.rows)}")
        filled = self._fill(self.dx)
        if len(self.fiberId) == 1:
            # Duplicate the single fiber, so we can interpolate (trivially) in fiberId
            fiberId = np.array([self.fiberId[0] - 0.5, self.fiberId[0] + 0.5])
            filled = np.concatenate([filled, filled])
        else:
            fiberId = self.fiberId.astype(float)
        self._spline = scipy.interpolate.RectBivariateSpline(fiberId, self.rows, filled, kx=1, ky=3, s=0)
        self._fiberRange = (fiberId[0], fiberId[-1])

    def _fill(self, dx: np.ndarray) -> np.ndarray:
        """Fill non-finite values by interpolation

        Within each fiber, values are interpolated linearly in row (with the
        nearest value beyond the ends). Fibers with no finite values are
        interpolated linearly in fiberId from the other fibers.

        Parameters
        ----------
        dx : `numpy.ndarray` of `float`, shape ``(F, R)``
            Values to fill.

        Returns
        -------
        filled : `numpy.ndarray` of `float`, shape ``(F, R)``
            Filled values.
        """
        filled = dx.copy()
        goodFiber = np.zeros(len(self.fiberId), dtype=bool)
        for ii in range(len(self.fiberId)):
            good = np.isfinite(filled[ii])
            if not np.any(good):
                continue
            goodFiber[ii] = True
            if not np.all(good):
                filled[ii] = np.interp(self.rows, self.rows[good], filled[ii][good])
        if not np.any(goodFiber):
            raise RuntimeError("No finite values in trace peak correction")
        for jj in range(len(self.rows)):
            filled[~goodFiber, jj] = np.interp(
                self.fiberId[~goodFiber], self.fiberId[goodFiber], filled[goodFiber, jj]
            )
        return filled

    @classmethod
    def fromPsf(
        cls,
        psf: Psf,
        detectorMap: DetectorMap,
        numFibers: int = 40,
        numRows: int = 40,
        margin: int = 20,
        fiberId: Optional[np.ndarray] = None,
        numPhases: int = 4,
        rowRange: Optional[Tuple[float, float]] = None,
        maxCoreNegativity: Optional[float] = None,
        maxCorrection: Optional[float] = None,
        **kwargs,
    ) -> "TracePeakCorrection":
        """Calculate the correction from a PSF model

        Traces are measured at integer rows, so the grid uses integer rows.
        Lines are measured at all sub-pixel phases, and the line peak depends
        on the phase, so we average over ``numPhases`` sub-pixel phases in y
        (following the trace in x). The trace peak (measured on the PSF
        summed over y) hardly depends on the phase in y.

        Parameters
        ----------
        psf : `lsst.afw.detection.Psf`
            Point-spread function model.
        detectorMap : `pfs.drp.stella.DetectorMap`
            Mapping from fiberId,wavelength to x,y, for the trace positions.
        numFibers : `int`
            Maximum number of fibers in the grid.
        numRows : `int`
            Number of rows in the grid.
        margin : `int`
            Margin (pixels) from the top and bottom of the detector.
        fiberId : `numpy.ndarray` of `int`, optional
            Fibers from which to select the grid. Defaults to all fibers in
            the ``detectorMap``.
        numPhases : `int`
            Number of sub-pixel phases in y over which to average.
        rowRange : `tuple` of two `float`, optional
            Range of rows over which the PSF model is reliable (e.g., the
            range covered by its candidates; see
            `getPsfCandidateRowRange`). Grid points outside this range are
            replaced by the nearest reliable values.
        maxCoreNegativity : `float`, optional
            Maximum negative pixel value in the core of the PSF model,
            relative to its peak (see `measurePsfCoreNegativity`). Grid points
            where the PSF model has more negative pixels are unreliable, and
            are replaced by interpolating between the reliable values.
        maxCorrection : `float`, optional
            Maximum absolute correction (pixels). Grid points with a larger
            correction come from a broken PSF model (real corrections are a
            few hundredths of a pixel), and are replaced by interpolating
            between the reliable values.
        **kwargs
            Additional parameters for `calculatePsfPeakOffsets`.

        Returns
        -------
        self : `TracePeakCorrection`
            Correction to trace positions.
        """
        if numPhases < 1:
            raise ValueError(f"numPhases must be positive; got {numPhases}")
        grid = makeFiberRowGrid(detectorMap, numFibers, numRows, margin, fiberId, roundRows=True)
        fiberGrid, rowGrid = np.meshgrid(grid.fiberId, grid.rows, indexing="ij")
        dx = np.zeros((numPhases,) + grid.xx.shape, dtype=float)
        for ii, phase in enumerate(np.arange(numPhases) / numPhases):
            yy = rowGrid + phase
            xx = grid.xx if phase == 0 else detectorMap.getXCenter(fiberGrid.flatten(), yy.flatten())
            xx = np.where(np.isfinite(grid.xx), np.reshape(xx, grid.xx.shape), np.nan)
            offsets = calculatePsfPeakOffsets(psf, xx.flatten(), yy.flatten(), **kwargs)
            dx[ii] = offsets.traceToLineX.reshape(grid.xx.shape)
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)  # All-NaN slices
            mean = np.nanmean(dx, axis=0)

        valid = np.isfinite(grid.xx)
        if rowRange is not None:
            valid &= (rowGrid >= rowRange[0]) & (rowGrid <= rowRange[1])
        if maxCoreNegativity is not None:
            negativity = np.full(grid.xx.shape, np.nan)
            negativity[valid] = measurePsfCoreNegativity(psf, grid.xx[valid], rowGrid[valid])
            valid &= negativity >= -maxCoreNegativity
        if maxCorrection is not None:
            with np.errstate(invalid="ignore"):
                valid &= ~(np.abs(mean) > maxCorrection)
        numInvalid = int(np.sum(np.isfinite(grid.xx) & ~valid))
        if not np.any(valid & np.isfinite(mean)):
            raise RuntimeError("No grid points with a reliable PSF model for the trace peak correction")
        mean[~valid] = np.nan
        return cls(grid.fiberId, grid.rows, mean, numInvalid=numInvalid)

    def __call__(self, fiberId: np.ndarray, row: np.ndarray) -> np.ndarray:
        """Evaluate the correction

        Parameters
        ----------
        fiberId : array_like of `int`
            Fiber identifiers.
        row : array_like of `float`
            Rows (pixels).

        Returns
        -------
        dx : `numpy.ndarray` of `float`
            Correction (pixels) to add to trace positions.
        """
        fiberId, row = np.broadcast_arrays(np.asarray(fiberId, dtype=float), np.asarray(row, dtype=float))
        ff = np.clip(fiberId, *self._fiberRange)
        rr = np.clip(row, self.rows[0], self.rows[-1])
        return self._spline.ev(ff.ravel(), rr.ravel()).reshape(fiberId.shape)
