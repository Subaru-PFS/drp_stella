from typing import Iterable, List

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

import lsst.afw.geom as afwGeom
import lsst.geom as geom
import lsst.meas.algorithms as measAlg
import lsst.meas.extensions.piff.piffPsfDeterminer  # noqa: F401  (registers "piff" in psfDeterminerRegistry)
from lsst.afw.image import ExposureF, Mask, makeExposure
from lsst.afw.table import SourceCatalog
from lsst.meas.algorithms import MakePsfCandidatesTask, ReserveSourcesTask
from lsst.pex.config import ConfigurableField, Field, ListField
from lsst.pipe.base import PipelineTask, PipelineTaskConfig, PipelineTaskConnections, Struct
from lsst.pipe.base import QuantumContext
from lsst.pipe.base.connections import InputQuantizedConnection, OutputQuantizedConnection
from lsst.pipe.base.connectionTypes import Input as InputConnection
from lsst.pipe.base.connectionTypes import Output as OutputConnection
from lsst.pipe.base.connectionTypes import PrerequisiteInput as PrerequisiteConnection

from .adjustDetectorMap import AdjustDetectorMapTask
from .centroidLines import CentroidLinesTask
from .datamodel import PfsConfig
from .DetectorMapContinued import DetectorMap
from .readLineList import ReadLineListTask
from .referenceLine import ReferenceLineStatus

__all__ = (
    "FitImagePsfTask",
    "FitImagePsfQaTask",
    "selectGoodSources",
    "selectReserved",
    "maskNeighboringFibers",
    "excludeNearBrighterInvisibleLines",
    "measureLitFiberSeparation",
    "stackResiduals",
    "compareCandidateToModel",
    "selectOutliers",
    "makeCandidateTable",
)

# Size (pixels) of PSF candidate stamps; the fit and QA must use the same size. This must be at least
# modelSize/samplingSize (13/0.7 = 18.6 pixels).
DEFAULT_KERNEL_SIZE = 19


def selectGoodSources(catalog: SourceCatalog, badLineStatus: ReferenceLineStatus) -> np.ndarray:
    """Select sources suitable for use as PSF candidates

    Parameters
    ----------
    catalog : `lsst.afw.table.SourceCatalog`
        Catalog of line measurements, as returned by
        `CentroidLinesTask.measureCatalog`.
    badLineStatus : `pfs.drp.stella.ReferenceLineStatus`
        Combined status bits that disqualify a line from PSF fitting.

    Returns
    -------
    good : `numpy.ndarray` of `bool`
        True for rows that are suitable for use as PSF candidates.
    """
    status = catalog["status"].astype(np.int64)
    return (
        ~catalog["ignore"]
        & ((status & int(badLineStatus)) == 0)
        & ~catalog["centroid_flag"]
        & ~catalog["flux_flag"]
    )


def selectReserved(catalog: SourceCatalog, visit: int, fraction: float, seed: int = 0) -> np.ndarray:
    """Select line measurements to reserve from the PSF fit

    The selection of each line is random, but determined by the visit, fiberId
    and wavelength of the line (and the ``seed``), rather than by its position
    in the catalog. This means that `FitImagePsfTask` and `FitImagePsfQaTask`
    select the same lines, even if their catalogs differ in order or
    composition.

    Parameters
    ----------
    catalog : `lsst.afw.table.SourceCatalog`
        Line measurements, with ``fiberId`` and ``wavelength`` columns.
    visit : `int`
        Visit identifier for the measurements.
    fraction : `float`
        Fraction of lines to reserve.
    seed : `int`, optional
        Seed for the random number generator.

    Returns
    -------
    reserved : `numpy.ndarray` of `bool`
        Whether each line is reserved.
    """
    reserved = np.zeros(len(catalog), dtype=bool)
    if fraction <= 0:
        return reserved
    for ii, (fiberId, wavelength) in enumerate(zip(catalog["fiberId"], catalog["wavelength"])):
        rng = np.random.default_rng([seed, visit, int(fiberId), int(np.round(wavelength*1.0e4))])
        reserved[ii] = rng.random() < fraction
    return reserved


def maskNeighboringFibers(
    candidates: List,
    catalog: SourceCatalog,
    detectorMap: DetectorMap,
    referenceLines,
    exposureHeight: int,
    halfWidth: float,
    halfHeight: float,
    threshold: float | None,
    log=None,
) -> None:
    """Mask out neighboring fibers' arc lines that fall in a stamp

    Fibers that are supposed to be unilluminated (or blocked) are not
    always perfectly dark, and a faint, leaked arc line can land inside a
    neighboring fiber's PSF-candidate stamp (fiber pitch is typically only
    a few times the stamp size). In a dense exposure (all fibers lit), the
    neighboring fibers' lines are fully illuminated, and lie close to the
    edges of the stamp. For each candidate, we check every *other* fiber
    near the stamp, at every reference line's expected position for that
    fiber; if the box around that position overlaps the stamp, and there's
    a real peak there (not just noise), we mask the overlap. If there's no
    significant peak, that fiber is taken to be genuinely dark there, and
    nothing is masked -- so this only ever removes pixels that show actual
    signal, not whole trace columns. If ``threshold`` is `None`, there is no
    test for a peak, and every neighboring fiber's line is masked: in sparse
    exposures, the unlit fibers carry a little of the arc light (of order 2% of
    the peak), which is too faint to detect in an individual stamp but
    contaminates the fit.

    The test for a peak must not be fooled by the candidate's own wings,
    which (for a bright line) are significant at the inner edge of a
    neighbor's box. We therefore require that the column of the neighbor's
    line (or the stamp edge, if the line is outside the stamp) is
    significantly brighter than the column two pixels closer to the
    candidate (summed over three rows around the line): the candidate's own
    light declines away from the candidate, while a neighbor's light
    increases towards the neighbor.

    This relies on the candidate's stamp already being cached at
    ``config.makePsfCandidates.kernelSize`` (matching
    ``config.psfDeterminer.stampSize``, set in `FitImagePsfConfig.setDefaults`)
    so that the mask edits made here on ``cand.getMaskedImage()`` are the
    same pixels the determiner later reads, rather than a fresh re-extraction
    from the original (unmasked) exposure.

    Parameters
    ----------
    candidates : `list` of `lsst.meas.algorithms.PsfCandidate`
        Candidates to mask, modified in-place.
    catalog : `lsst.afw.table.SourceCatalog`
        Catalog aligned 1:1 with ``candidates``, providing each one's
        ``fiberId``.
    detectorMap : `pfs.drp.stella.DetectorMap`
        Mapping of fiberId,wavelength to x,y.
    referenceLines : `pfs.drp.stella.ReferenceLineSet`
        Reference lines for this visit, used to predict where a
        neighboring fiber's arc lines would fall.
    exposureHeight : `int`
        Height of the exposure the candidates were drawn from, for
        clipping row lookups.
    halfWidth : `float`
        Half-width (pixels, cross-dispersion) of the local box masked
        around a neighboring fiber's arc line.
    halfHeight : `float`
        Half-height (pixels, dispersion direction) of the local box.
    threshold : `float` or `None`
        Signal-to-noise threshold for a neighboring fiber's arc line to be
        considered a real peak: the significance of the excess in the
        neighbor's column over the column two pixels closer to the
        candidate. If `None`, every neighboring fiber's line is masked.
    log : optional
        Logger (with a ``debug`` method) to report how many stamps/positions
        were affected. If not provided, nothing is logged.
    """
    if not candidates or len(referenceLines) == 0:
        return
    fiberId = detectorMap.fiberId
    wavelength = referenceLines.wavelength
    # x-position of every fiber, at every row: computed once per exposure, reused for every candidate.
    xCenter = np.array([detectorMap.getXCenter(int(ff)) for ff in fiberId])

    numMasked = 0
    numChecked = 0
    for cand, targetFiberId in zip(candidates, catalog["fiberId"]):
        stamp = cand.getMaskedImage()
        bbox = stamp.getBBox()
        x0, y0 = bbox.getMinX(), bbox.getMinY()
        width, height = bbox.getWidth(), bbox.getHeight()
        xc, yc = cand.getXCenter(), cand.getYCenter()

        row0 = int(np.clip(round(yc), 0, exposureHeight - 1))
        # Neighbors whose box can overlap the stamp, plus a margin for trace slope across the stamp
        searchHalfWidth = 0.5 * width + halfWidth + 5.0
        nearby = np.flatnonzero(
            (np.abs(xCenter[:, row0] - xc) < searchHalfWidth) & (fiberId != targetFiberId)
        )
        if len(nearby) == 0:
            continue

        imageArray = stamp.image.array
        varianceArray = stamp.variance.array
        maskArray = stamp.mask.array
        badBit = stamp.mask.getPlaneBitMask("BAD")
        stampWasMasked = False
        boxHalfWidth = int(np.ceil(halfWidth))
        boxHalfHeight = int(np.ceil(halfHeight))
        targetCol = xc - x0

        for ff in nearby:
            points = detectorMap.findPoint(int(fiberId[ff]), wavelength)
            px, py = points[:, 0], points[:, 1]
            finite = np.isfinite(px) & np.isfinite(py)
            # Box around each line, in stamp pixels, clipped to the stamp: the line itself needn't be
            # within the stamp (e.g., a lit neighbor in a dense exposure is close to the stamp edge).
            col = np.round(px[finite] - x0).astype(int)
            row = np.round(py[finite] - y0).astype(int)
            colLo = np.maximum(0, col - boxHalfWidth)
            colHi = np.minimum(width, col + boxHalfWidth + 1)
            rowLo = np.maximum(0, row - boxHalfHeight)
            rowHi = np.minimum(height, row + boxHalfHeight + 1)
            overlaps = (colLo < colHi) & (rowLo < rowHi)
            for cc, rr, cLo, cHi, rLo, rHi in zip(
                col[overlaps],
                row[overlaps],
                colLo[overlaps],
                colHi[overlaps],
                rowLo[overlaps],
                rowHi[overlaps],
            ):
                numChecked += 1
                if threshold is not None:
                    # Compare the neighbor's column with the column two pixels closer to the candidate
                    peakCol = int(np.clip(cc, 0, width - 1))
                    innerCol = int(np.clip(peakCol - 2 * np.sign(cc - targetCol), 0, width - 1))
                    if innerCol == peakCol:
                        continue
                    rows = slice(
                        int(np.clip(rr - 1, 0, height - 1)), int(np.clip(rr + 1, 0, height - 1)) + 1
                    )
                    excess = np.sum(imageArray[rows, peakCol]) - np.sum(imageArray[rows, innerCol])
                    noise = np.sqrt(
                        np.sum(varianceArray[rows, peakCol]) + np.sum(varianceArray[rows, innerCol])
                    )
                    with np.errstate(invalid="ignore", divide="ignore"):
                        snr = excess / noise
                    if not np.isfinite(snr) or snr < threshold:
                        continue  # no significant peak here: this fiber is genuinely dark, nothing to mask
                maskArray[rLo:rHi, cLo:cHi] |= badBit
                stampWasMasked = True
        if stampWasMasked:
            numMasked += 1
    if log is not None:
        log.debug(
            "Masked a neighboring-fiber line in %d/%d candidate stamps (%d neighbor positions checked)",
            numMasked,
            len(candidates),
            numChecked,
        )


def excludeNearBrighterInvisibleLines(lines, exclusionRadius: float) -> int:
    """Flag lines that have a brighter ``NOT_VISIBLE`` line nearby

    `ReferenceLineSet.applyExclusionZone` ignores lines flagged
    ``NOT_VISIBLE``, but that flag is applied to some very bright lines (e.g.,
    NeI 837.99 nm, which saturates) as well as to faint ones. A faint line
    next to such a bright line is a poor PSF candidate, as its stamp contains
    the bright line. We flag as ``BLEND`` any line that is not ``NOT_VISIBLE``
    and has a brighter ``NOT_VISIBLE`` line within ``exclusionRadius``. Lines
    that are not visible because they're faint don't exclude anything, as
    they're fainter than the lines we use.

    Parameters
    ----------
    lines : `pfs.drp.stella.ReferenceLineSet`
        Reference lines; modified in-place.
    exclusionRadius : `float`
        Radius in wavelength (nm) around each line.

    Returns
    -------
    numExcluded : `int`
        Number of lines newly flagged.
    """
    if len(lines) == 0 or exclusionRadius <= 0:
        return 0
    status = np.asarray(lines.status)
    wavelength = np.asarray(lines.wavelength, dtype=float)
    intensity = np.asarray(lines.intensity, dtype=float)
    isInvisible = (status & ReferenceLineStatus.NOT_VISIBLE) != 0
    bright = isInvisible & np.isfinite(intensity) & (intensity > 0)
    if not np.any(bright):
        return 0
    order = np.argsort(wavelength[bright])
    brightWavelength = wavelength[bright][order]
    brightIntensity = intensity[bright][order]
    low = np.searchsorted(brightWavelength, wavelength - exclusionRadius, side="left")
    high = np.searchsorted(brightWavelength, wavelength + exclusionRadius, side="right")
    numExcluded = 0
    for ii in np.flatnonzero(~isInvisible & (high > low)):
        neighbors = brightIntensity[low[ii]:high[ii]]
        # A line of unknown intensity is excluded by any bright neighbor
        if np.isfinite(intensity[ii]) and not np.any(neighbors > intensity[ii]):
            continue
        if (status[ii] & ReferenceLineStatus.BLEND) == 0:
            numExcluded += 1
        status[ii] |= ReferenceLineStatus.BLEND
    lines.status[:] = status
    return numExcluded


def measureLitFiberSeparation(detectorMap: DetectorMap, fiberId: np.ndarray | None = None) -> float:
    """Measure the median separation between adjacent lit fibers

    Parameters
    ----------
    detectorMap : `pfs.drp.stella.DetectorMap`
        Mapping of fiberId,wavelength to x,y.
    fiberId : `numpy.ndarray` of `int`, optional
        Lit fibers. If not provided, all fibers in the ``detectorMap`` are
        taken to be lit.

    Returns
    -------
    separation : `float`
        Median separation (pixels) between the traces of adjacent lit
        fibers, at the middle row of the detector; infinite if there are
        fewer than two lit fibers.
    """
    lit = detectorMap.fiberId
    if fiberId is not None:
        lit = lit[np.isin(lit, fiberId)]
    if len(lit) < 2:
        return np.inf
    row = np.full(len(lit), detectorMap.bbox.getCenterY(), dtype=float)
    xCenter = np.sort(detectorMap.getXCenter(lit, row))
    separation = np.diff(xCenter[np.isfinite(xCenter)])
    return float(np.median(separation)) if len(separation) > 0 else np.inf


def stackResiduals(
    stackSum: np.ndarray, stackCount: np.ndarray, numStacked: int, minFraction: float
) -> np.ndarray:
    """Calculate the mean of stacked residual stamps

    A pixel that is masked in most of the stamps would show the mean of the
    few stamps in which it is not masked, which can be misleading (e.g.,
    where the neighboring fibers are masked, it shows only the candidates
    that have no neighbor there), so such pixels are set to NaN.

    Parameters
    ----------
    stackSum : `numpy.ndarray`
        Sum of the residuals for each pixel, over the stamps in which the
        pixel is not masked.
    stackCount : `numpy.ndarray`
        Number of stamps in which each pixel is not masked.
    numStacked : `int`
        Number of stamps stacked.
    minFraction : `float`
        Minimum fraction of the stamps in which a pixel must be unmasked for
        the mean to be reported.

    Returns
    -------
    mean : `numpy.ndarray`
        Mean residual for each pixel; NaN where there are too few stamps.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = stackSum / np.maximum(stackCount, 1)
    mean[(stackCount == 0) | (stackCount < minFraction * numStacked)] = np.nan
    return mean


def compareCandidateToModel(
    psf, candidate, badMask: int, numCenterIterations: int = 2, maxShift: float = 1.0
) -> Struct | None:
    """Compare a PSF candidate's stamp with the PSF model

    The model is scaled to the stamp (a free amplitude) using the pixels
    that are unmasked, with positive and finite variance.

    The center of the model is also fit: the candidate's position comes from
    the line measurement (the peak of the line), but the PSF model (e.g.,
    piff's) may be centered differently (e.g., on the centroid), and the
    difference would inflate the chi^2 of an asymmetric PSF. The shift is
    measured by a linear fit with the derivatives of the model with respect
    to its center, and the model is re-evaluated at the shifted center.

    Parameters
    ----------
    psf : `lsst.afw.detection.Psf`
        PSF model.
    candidate : `lsst.meas.algorithms.PsfCandidate`
        PSF candidate; its cached (neighbor-masked) stamp is used.
    badMask : `int`
        Bitmask of mask planes to exclude.
    numCenterIterations : `int`, optional
        Number of iterations of fitting the center; zero to use the
        candidate's position.
    maxShift : `float`, optional
        Maximum shift of the center in each dimension (pixels).

    Returns
    -------
    comparison : `lsst.pipe.base.Struct` or `None`
        ``reducedChi2`` (`float`: chi^2 per degree of freedom, with
        degrees of freedom for the amplitude and the center), ``chi``
        (`numpy.ndarray`: the residual image in units of sigma, NaN where
        excluded), ``numGood`` (`int`: number of pixels used), and
        ``xShift``, ``yShift`` (`float`: shift of the model center from the
        candidate's position, pixels); or `None` if the comparison isn't
        possible (e.g., fewer than 10 good pixels).
    """
    xCenter, yCenter = candidate.getXCenter(), candidate.getYCenter()
    try:
        stamp = candidate.getMaskedImage()  # cached at the kernelSize, already neighbor-masked
    except Exception:
        return None
    stampBox = stamp.getBBox()

    def evaluateModel(xx: float, yy: float) -> np.ndarray:
        """Evaluate the model on the stamp, NaN where it doesn't reach"""
        image = psf.computeImage(geom.Point2D(xx, yy))
        model = np.full(stamp.image.array.shape, np.nan, dtype=float)
        overlap = image.getBBox()
        overlap.clip(stampBox)
        if overlap.isEmpty():
            return model
        model[
            overlap.getMinY() - stampBox.getMinY():overlap.getMaxY() - stampBox.getMinY() + 1,
            overlap.getMinX() - stampBox.getMinX():overlap.getMaxX() - stampBox.getMinX() + 1,
        ] = image[overlap].array
        return model

    image = stamp.image.array.astype(float)
    variance = stamp.variance.array.astype(float)
    usable = ((stamp.mask.array & badMask) == 0) & (variance > 0) & np.isfinite(variance) & np.isfinite(image)
    if usable.sum() < 10:
        return None

    xShift = yShift = 0.0
    step = 0.1  # pixels, for numerical derivatives
    try:
        for _ in range(numCenterIterations):
            xx = xCenter + xShift
            yy = yCenter + yShift
            model = evaluateModel(xx, yy)
            dModelDx = (evaluateModel(xx + step, yy) - evaluateModel(xx - step, yy)) / (2 * step)
            dModelDy = (evaluateModel(xx, yy + step) - evaluateModel(xx, yy - step)) / (2 * step)
            good = usable & np.isfinite(model) & np.isfinite(dModelDx) & np.isfinite(dModelDy)
            if good.sum() < 10:
                break
            weight = 1.0 / np.sqrt(variance[good])
            design = np.array([model[good], dModelDx[good], dModelDy[good]]).T * weight[:, np.newaxis]
            coeffs = np.linalg.lstsq(design, image[good] * weight, rcond=None)[0]
            if coeffs[0] <= 0:
                break
            # image ~ amplitude*(model + dx*dModel/dx + dy*dModel/dy)
            xShift = float(np.clip(xShift + coeffs[1] / coeffs[0], -maxShift, maxShift))
            yShift = float(np.clip(yShift + coeffs[2] / coeffs[0], -maxShift, maxShift))
        model = evaluateModel(xCenter + xShift, yCenter + yShift)
    except Exception:
        return None

    good = usable & np.isfinite(model)
    numGood = int(good.sum())
    if numGood < 10:
        return None
    sumModelModel = np.sum(model[good] ** 2 / variance[good])
    if sumModelModel <= 0:
        return None
    amplitude = np.sum(model[good] * image[good] / variance[good]) / sumModelModel
    with np.errstate(invalid="ignore", divide="ignore"):
        chi = (image - amplitude * model) / np.sqrt(variance)
    chi[~good] = np.nan
    numParameters = 3 if numCenterIterations > 0 else 1
    reducedChi2 = float(np.sum(chi[good] ** 2) / max(numGood - numParameters, 1))
    return Struct(reducedChi2=reducedChi2, chi=chi, numGood=numGood, xShift=xShift, yShift=yShift)


def makeCandidateTable(
    catalog: SourceCatalog, visit: np.ndarray, reserved: np.ndarray, selectedIds: set, usedIds: set
) -> pd.DataFrame:
    """Make a table of PSF candidates and what became of them in the fit

    Parameters
    ----------
    catalog : `lsst.afw.table.SourceCatalog`
        Line measurements of the candidates.
    visit : `numpy.ndarray` of `int`
        Visit of each candidate.
    reserved : `numpy.ndarray` of `bool`
        Whether each candidate was reserved from the fit.
    selectedIds : `set` of `int`
        Source ids of the candidates sent to the PSF determiner.
    usedIds : `set` of `int`
        Source ids of the candidates used in the final fit (after outlier
        rejection).

    Returns
    -------
    table : `pandas.DataFrame`
        Columns ``visit``, ``fiberId``, ``wavelength``, ``x``, ``y``,
        ``reserved``, ``selected`` (sent to the PSF determiner; candidates
        that were neither reserved nor selected were dropped to limit the
        number), ``used`` (in the final fit) and ``outlier`` (selected but
        rejected as an outlier).
    """
    catalog = catalog.copy(deep=True)  # Contiguous, for column access
    ids = catalog["id"]
    selected = np.isin(ids, list(selectedIds))
    used = np.isin(ids, list(usedIds))
    return pd.DataFrame(
        dict(
            visit=np.asarray(visit, dtype=int),
            fiberId=np.asarray(catalog["fiberId"], dtype=np.int32),
            wavelength=np.asarray(catalog["wavelength"], dtype=float),
            x=np.asarray(catalog.getX(), dtype=float),
            y=np.asarray(catalog.getY(), dtype=float),
            reserved=np.asarray(reserved, dtype=bool),
            selected=selected,
            used=used,
            outlier=selected & ~used,
        )
    )


def candidateFlux(candidate) -> float:
    """Return the line flux of a PSF candidate (NaN if unavailable)"""
    try:
        return float(candidate.getSource()["flux_instFlux"])
    except Exception:
        return np.nan


def selectOutliers(reducedChi2: np.ndarray, factor: float, maxFraction: float) -> Struct:
    """Select PSF candidates that are outliers in chi^2

    An outlier has a reduced chi^2 more than ``factor`` times the median.
    At most ``maxFraction`` of the candidates are selected (the worst ones).
    Candidates with a non-finite chi^2 (which couldn't be compared with the
    model) are never selected.

    Parameters
    ----------
    reducedChi2 : `numpy.ndarray` of `float`
        Reduced chi^2 of each candidate.
    factor : `float`
        Threshold, as a multiple of the median reduced chi^2.
    maxFraction : `float`
        Maximum fraction of the candidates to select.

    Returns
    -------
    select : `numpy.ndarray` of `bool`
        Whether each candidate is an outlier.
    threshold : `float`
        Threshold in reduced chi^2 that was applied.
    median : `float`
        Median reduced chi^2.
    """
    reducedChi2 = np.asarray(reducedChi2, dtype=float)
    select = np.zeros(len(reducedChi2), dtype=bool)
    finite = np.isfinite(reducedChi2)
    if not np.any(finite):
        return Struct(select=select, threshold=np.nan, median=np.nan)
    median = float(np.median(reducedChi2[finite]))
    threshold = factor * median
    with np.errstate(invalid="ignore"):
        select = finite & (reducedChi2 > threshold)
    maxNumber = int(maxFraction * len(reducedChi2))
    if select.sum() > maxNumber:
        # Select only the worst
        worst = np.argsort(np.where(select, reducedChi2, -np.inf))[::-1][:maxNumber]
        select[:] = False
        select[worst] = True
    return Struct(select=select, threshold=threshold, median=median)


def selectEvenlyInRows(rows: np.ndarray, maxNumber: int, numBins: int, seed: int = 0) -> np.ndarray:
    """Select a limited number of candidates, spread evenly in rows

    The arc lines are concentrated in a few rows, so a random selection is
    dominated by those rows, leaving the PSF model poorly constrained in rows
    with fewer lines. Instead, we divide the range of rows into bins, and
    select an equal number from each bin; bins with fewer candidates than
    their share keep all of them, and the remainder is shared among the other
    bins. Within each bin, the selection is random.

    Parameters
    ----------
    rows : `numpy.ndarray` of `float`
        Row of each candidate.
    maxNumber : `int`
        Maximum number of candidates to select.
    numBins : `int`
        Number of bins in rows.
    seed : `int`, optional
        Seed for the random number generator.

    Returns
    -------
    select : `numpy.ndarray` of `bool`
        True for candidates that are selected.
    """
    rows = np.asarray(rows, dtype=float)
    if len(rows) <= maxNumber:
        return np.ones(len(rows), dtype=bool)
    edges = np.linspace(rows.min(), rows.max(), numBins + 1)
    binIndex = np.clip(np.digitize(rows, edges) - 1, 0, numBins - 1)
    counts = np.bincount(binIndex, minlength=numBins)

    # Share out the quota: bins with fewer than an equal share keep them all
    quota = np.zeros(numBins, dtype=int)
    remaining = maxNumber
    unfilled = counts > 0
    while remaining > 0 and np.any(unfilled):
        share = remaining // np.sum(unfilled)
        if share == 0:
            # Fewer left than bins: give one each to the fullest bins
            order = np.argsort(-(counts - quota) * unfilled, kind="stable")
            quota[order[:remaining]] += 1
            break
        for bb in np.nonzero(unfilled)[0]:
            add = min(share, counts[bb] - quota[bb])
            quota[bb] += add
            remaining -= add
        unfilled = quota < counts

    rng = np.random.default_rng(seed)
    select = np.zeros(len(rows), dtype=bool)
    for bb in range(numBins):
        indices = np.nonzero(binIndex == bb)[0]
        select[rng.choice(indices, size=quota[bb], replace=False)] = True
    return select


def getNeighborMaskParameters(config, isDense: bool) -> tuple[float, float | None]:
    """Get the parameters for masking neighboring fibers' lines

    Parameters
    ----------
    config : `FitImagePsfConfig` or `FitImagePsfQaConfig`
        Configuration, with the neighbor-masking parameters.
    isDense : `bool`
        Is the exposure dense (lit fibers closer together than the stamp)?

    Returns
    -------
    halfWidth : `float`
        Half-width (pixels) of the box to mask.
    threshold : `float` or `None`
        Signal-to-noise threshold for masking, or `None` to mask regardless.
    """
    if not isDense and config.doMaskSparseNeighbors:
        return config.sparseNeighborMaskHalfWidth, None
    return config.neighborMaskHalfWidth, config.neighborPeakThreshold


class FitImagePsfConnections(PipelineTaskConnections, dimensions=("instrument", "arm", "spectrograph")):
    """Connections for FitImagePsfTask"""

    exposures = InputConnection(
        name="calexp",
        doc="Calibrated exposures (from ReduceExposureTask, with scattered light subtracted), one per "
        "visit, with different fibers lit",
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
        "That for the first visit is used; it may have been measured from a different visit (so may not "
        "precisely apply to any of these exposures; see adjustedDetectorMaps).",
        storageClass="DetectorMap",
        dimensions=("instrument", "visit", "arm", "spectrograph"),
        multiple=True,
    )
    psf = OutputConnection(
        name="imagePsf_candidate",
        doc="PSF fit from isolated fiber images, treating the data as ordinary imaging data",
        storageClass="Psf",
        dimensions=("instrument", "arm", "spectrograph"),
        isCalibration=True,
    )
    adjustedDetectorMaps = OutputConnection(
        name="detectorMap_imagePsf",
        doc="detectorMap, adjusted to each individual visit (slit/optics can drift between the "
        "calib's own visit and these); for reuse by e.g. FitImagePsfQaTask.",
        storageClass="DetectorMap",
        dimensions=("instrument", "visit", "arm", "spectrograph"),
        multiple=True,
    )
    candidates = OutputConnection(
        name="imagePsfCandidates",
        doc="PSF candidates, with what became of each in the fit (reserved, selected, used, outlier); "
        "for reuse by e.g. FitImagePsfQaTask.",
        storageClass="DataFrame",
        dimensions=("instrument", "arm", "spectrograph"),
    )


class FitImagePsfConfig(PipelineTaskConfig, pipelineConnections=FitImagePsfConnections):
    """Configuration for FitImagePsfTask"""

    readLineList = ConfigurableField(target=ReadLineListTask, doc="Read line lists")
    centroidLines = ConfigurableField(target=CentroidLinesTask, doc="Find and measure isolated line images")
    makePsfCandidates = ConfigurableField(target=MakePsfCandidatesTask, doc="Make PSF candidates")
    reserve = ConfigurableField(target=ReserveSourcesTask, doc="Reserve some sources for validation")
    adjustDetectorMap = ConfigurableField(
        target=AdjustDetectorMapTask,
        doc="Adjust the (possibly different-visit) calib detectorMap to each individual exposure",
    )
    doMaskSparseNeighbors = Field(
        dtype=bool,
        default=True,
        doc="In sparse exposures, mask every neighboring (unlit) fiber's arc lines in a stamp, without "
        "requiring a significant peak? The unlit fibers carry a little of the arc light (of order 2% of "
        "the peak), which is too faint to detect in an individual stamp, but contaminates the fit.",
    )
    sparseNeighborMaskHalfWidth = Field(
        dtype=float,
        default=2.0,
        doc="Half-width (pixels, cross-dispersion) of the box masked around a neighboring fiber's arc line "
        "in sparse exposures, if doMaskSparseNeighbors. Narrower than neighborMaskHalfWidth, to preserve "
        "more of the candidate's own wings, as the light in the unlit fibers is faint.",
    )
    doExcludeNearInvisible = Field(
        dtype=bool,
        default=True,
        doc="Exclude lines that have a brighter NOT_VISIBLE line within the exclusion radius? Some very "
        "bright lines are flagged NOT_VISIBLE (e.g., because they saturate), which the exclusion zone "
        "otherwise ignores.",
    )
    computeExclusionRadius = Field(
        dtype=bool,
        default=True,
        doc="Automatically use (for this Task's own calls to readLineList.run only, without modifying "
        "readLineList.config, which may be frozen under pipetask) the greater of the configured "
        "readLineList.exclusionRadius and a value computed from makePsfCandidates.kernelSize and the "
        "detectorMap's own dispersion (nm/pixel), so a line only gets used as a PSF candidate if no "
        "other reference line falls within one stamp height of it. Set False to use "
        "readLineList.exclusionRadius as configured, with no automatic minimum.",
    )
    psfDeterminer = measAlg.psfDeterminerRegistry.makeField("PSF determination algorithm", default="piff")
    doRejectOutliers = Field(
        dtype=bool,
        default=True,
        doc="Reject candidates that the fitted PSF model doesn't fit (in chi^2) and refit? The PSF "
        "determiner's own outlier rejection (piff) measures chi^2 with the weights capped at its maxSNR, "
        "which hides the worst outliers: very bright lines (e.g., saturated or non-linear) that are badly "
        "fit, but carry the maximum weight.",
    )
    outlierFactor = Field(
        dtype=float,
        default=10.0,
        doc="Reject candidates with a reduced chi^2 (with the full variance) more than this multiple of the "
        "median, if doRejectOutliers.",
    )
    outlierMaxFraction = Field(
        dtype=float,
        default=0.2,
        doc="Maximum fraction of the candidates to reject in each iteration (the worst), if doRejectOutliers",
    )
    outlierMaxIter = Field(
        dtype=int,
        default=3,
        doc="Maximum number of iterations of rejecting outliers and refitting, if doRejectOutliers",
    )
    outlierMaskPlanes = ListField(
        dtype=str,
        default=["BAD", "CR", "INTRP", "SAT", "SUSPECT", "NO_DATA"],
        doc="Mask planes excluded from the chi^2 for outlier rejection (matches piff's zeroWeightMaskBits)",
    )
    badLineStatus = Field(
        dtype=str,
        default="NOT_VISIBLE,BLEND,SUSPECT,REJECTED",
        doc="Comma-separated ReferenceLineStatus names that disqualify a line from PSF fitting",
    )
    attachDummyWcs = Field(
        dtype=bool,
        default=True,
        doc="Attach a synthetic, trivial pixel-scale Wcs to each exposure? PFS exposures have no real "
        "Wcs, but some psfDeterminers (e.g. piff) unconditionally query the exposure's pixel scale.",
    )
    dummyPixelScale = Field(
        dtype=float,
        default=1.0,
        doc="Pixel scale (arcsec/pixel) of the synthetic Wcs attached when attachDummyWcs is True",
    )
    neighborMaskHalfWidth = Field(
        dtype=float,
        default=3.0,
        doc="Half-width (pixels, cross-dispersion) of the local box masked around a neighboring fiber's "
        "arc line, to guard against light leaking through fibers that are supposed to be "
        "unilluminated/blocked. Should be less than half the fiber pitch.",
    )
    neighborMaskHalfHeight = Field(
        dtype=float,
        default=5.0,
        doc="Half-height (pixels, dispersion direction) of the local box masked around a neighboring "
        "fiber's arc line.",
    )
    neighborPeakThreshold = Field(
        dtype=float,
        default=3.0,
        doc="Signal-to-noise threshold for a neighboring fiber's arc line to be considered a real, "
        "leaked peak (and so be masked): the significance of the excess in the neighbor's column over the "
        "column two pixels closer to the candidate. If a neighboring fiber shows no significant peak at a "
        "reference line's position, it is taken to be genuinely dark there, and nothing is masked.",
    )
    denseCandidateRatio = Field(
        dtype=float,
        default=1.0,
        optional=True,
        doc="Maximum ratio of the number of PSF candidates from dense exposures (lit fibers closer "
        "together than the PSF-candidate stamp) to the number from sparse exposures. The masking of "
        "neighboring fibers' lines in dense stamps biases the fit, so dense exposures are best used to "
        "constrain the PSF where the sparse exposures have no lines, without dominating it elsewhere. "
        "Only applied if there are both dense and sparse exposures; None means no limit.",
    )
    candidateRowBins = Field(
        dtype=int,
        default=20,
        optional=True,
        doc="Number of bins in rows over which to spread the candidates evenly, if there are more than "
        "the PSF determiner's maxCandidates. The arc lines are concentrated in a few rows, so the "
        "determiner's random selection leaves the PSF model poorly constrained elsewhere. None means "
        "leave the selection to the determiner.",
    )

    def setDefaults(self):
        super().setDefaults()
        # samplingSize=0.7 (see below) needs modelSize/samplingSize pixels of stamp to
        # validate; keep kernelSize in lock-step with it (see below).
        self.makePsfCandidates.kernelSize = DEFAULT_KERNEL_SIZE
        # The psfDeterminer must request candidate stamps at exactly this size, or it will silently
        # re-extract a fresh, unmasked copy from the original exposure instead of reusing the one we
        # mask in maskNeighboringFibers() (PsfCandidate only caches/reuses a stamp at one fixed size).
        determinerConfig = self.psfDeterminer["piff"]
        # The PSF has significant wings (~1% of the peak at 4-5 pixels), so the model needs to extend
        # beyond 11*0.7/2 = 3.85 pixels.
        determinerConfig.modelSize = 13
        determinerConfig.stampSize = self.makePsfCandidates.kernelSize
        # Default of 300 silently down-samples away most of our candidates; our informed
        # selection means we usually have far more good, isolated lines available than that.
        determinerConfig.maxCandidates = 1000
        # Several neighboring-fiber bands are typically masked within one stamp (see
        # neighborMaskHalfWidth), so the usual 0.5 minimum would reject most/all candidates.
        determinerConfig.minimumUnmaskedFraction = 0.3
        # Our fiber PSF core is undersampled (FWHM only ~3 pixels); the stack's generic default
        # of no oversampling (1.0) isn't fine enough to resolve it well.
        determinerConfig.samplingSize = 0.7


class FitImagePsfTask(PipelineTask):
    """Fit an LSST-style imaging PSF from a series of sparse-fiber exposures

    Some arc exposures expose only a subset of fibers (e.g. every 4th fiber).
    At that spacing, each lit fiber's arc lines are isolated point sources, so
    the image can be treated like ordinary astronomical imaging data, and the
    LSST stack's own PSF-determination machinery
    (`lsst.meas.algorithms`/`lsst.meas.extensions.piff`) can be used directly,
    rather than reimplementing PSF fitting ourselves.

    No single exposure covers the whole detector (only the lit fibers are
    useful), so we combine the isolated-source "stamps" from a series of
    exposures -- each with a different subset of fibers lit -- into a single
    list of PSF candidates before handing them to the (single-exposure) LSST
    stack PSF determiner.

    Sources are found using the existing `CentroidLinesTask` machinery: known
    arc lines are looked up via the ``detectorMap`` at the position of each
    lit fiber (per ``pfsConfig``), so this is an "informed" search rather than
    blind source detection.

    Dense exposures (with all fibers lit, so that the neighboring fibers' lines
    fall within each stamp) may also be included, to constrain the PSF where
    the sparse exposures have no usable lines (e.g., an exposure of a lamp
    with lines in a different part of the spectrum). An exposure is dense if
    the median separation between adjacent lit fibers is less than the stamp
    size. The neighbors' lines are masked in the dense stamps, which leaves
    the PSF wings poorly constrained and biases the fit, so if there are both
    dense and sparse exposures, the number of candidates from the dense
    exposures is limited to ``config.denseCandidateRatio`` times the number
    from the sparse exposures.
    """

    ConfigClass = FitImagePsfConfig
    _DefaultName = "fitImagePsf"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.makeSubtask("readLineList")
        self.makeSubtask("centroidLines")
        self.makeSubtask("makePsfCandidates")
        self.makeSubtask("adjustDetectorMap")
        self.makeSubtask("psfDeterminer")  # no schema: we're not adding any calib_psf_* flags via this path
        # PsfCandidate/the psfDeterminer expect slot_Shape and slot_PsfFlux to be set (CentroidLinesTask
        # only sets up slot_Centroid, since ArcLineSet consumers access fields by name instead).
        aliases = self.centroidLines.schema.getAliasMap()
        aliases.set("slot_Shape", self.centroidLines.shapeName)
        aliases.set("slot_PsfFlux", self.centroidLines.photometryName)
        # The reserve subtask adds a flag field to the schema, so it must be constructed after
        # centroidLines (whose schema it modifies) and before any catalogs are built from that schema.
        self.makeSubtask(
            "reserve",
            columnName="calib_psf",
            schema=self.centroidLines.schema,
            doc="Reserved from PSF determination for validation",
        )
        self.badLineStatus = ReferenceLineStatus.fromNames(
            *(name.strip() for name in self.config.badLineStatus.split(","))
        )

    def runQuantum(
        self,
        butler: QuantumContext,
        inputRefs: InputQuantizedConnection,
        outputRefs: OutputQuantizedConnection,
    ):
        # Match inputs and outputs explicitly by visit: the adjusted detectorMaps must be written to the
        # visit they came from.
        exposureRefs = sorted(inputRefs.exposures, key=lambda ref: ref.dataId["visit"])
        visits = [ref.dataId["visit"] for ref in exposureRefs]
        pfsConfigRefs = {ref.dataId["visit"]: ref for ref in inputRefs.pfsConfigs}
        detectorMapRefs = {ref.dataId["visit"]: ref for ref in inputRefs.detectorMaps}
        adjustedRefs = {ref.dataId["visit"]: ref for ref in outputRefs.adjustedDetectorMaps}
        arm = exposureRefs[0].dataId.arm.name
        spectrograph = exposureRefs[0].dataId.spectrograph.num

        exposures = [butler.get(ref) for ref in exposureRefs]
        pfsConfigs = [butler.get(pfsConfigRefs[vv]) for vv in visits]
        detectorMap = butler.get(detectorMapRefs[visits[0]])
        outputs = self.run(exposures, pfsConfigs, detectorMap, arm=arm, spectrograph=spectrograph)
        butler.put(outputs.psf, outputRefs.psf)
        butler.put(outputs.candidates, outputRefs.candidates)
        for vv, adjusted in zip(visits, outputs.adjustedDetectorMaps):
            butler.put(adjusted, adjustedRefs[vv])
        return outputs

    def run(
        self,
        exposures: Iterable[ExposureF],
        pfsConfigs: Iterable[PfsConfig],
        detectorMap: DetectorMap,
        arm: str = "",
        spectrograph: int = 0,
    ) -> Struct:
        """Fit a PSF from a series of sparse-fiber exposures

        Parameters
        ----------
        exposures : iterable of `lsst.afw.image.ExposureF`
            Calibrated exposures (with scattered light subtracted), one per
            visit, each with a different subset of fibers lit. All must be of the same detector (arm,
            spectrograph).
        pfsConfigs : iterable of `pfs.datamodel.PfsConfig`
            Top-end fiber configuration for each exposure, aligned 1:1 with
            ``exposures``.
        detectorMap : `pfs.drp.stella.DetectorMap`
            Mapping of fiberId,wavelength to x,y: the starting point for a
            per-visit adjustment (see `adjustDetectorMapForVisit`), since it
            may come from a different visit than any of these exposures.
        arm : `str`
            Spectrograph arm in use (``b``, ``r``, ``n``, ``m``); required in
            order to adjust the detectorMap for each visit.
        spectrograph : `int`, optional
            Spectrograph module number, for logging only.

        Returns
        -------
        psf : `lsst.afw.detection.Psf`
            Fitted PSF, valid across the combined spatial coverage of all the
            input exposures.
        cellSet : `lsst.afw.math.SpatialCellSet`
            PSF candidates used/rejected by the determiner, for diagnostics.
        usedCatalog : `lsst.afw.table.SourceCatalog`
            Combined catalog of line measurements that were available to the
            determiner (both used and reserved for validation).
        allCandidates : `list` of `lsst.meas.algorithms.PsfCandidate`
            PSF candidates for every row of ``usedCatalog`` (same order),
            including those reserved for validation (and so excluded from
            ``cellSet`, which only holds candidates seen by the determiner).
        adjustedDetectorMaps : `list` of `pfs.drp.stella.DetectorMap`
            The per-visit adjusted detectorMap for each input exposure (same
            order, one per element of ``exposures``).
        candidates : `pandas.DataFrame`
            What became of each candidate in ``allCandidates`` (same order);
            see `makeCandidateTable`.
        """
        exclusionRadius = None  # None means: leave readLineList.config.exclusionRadius as configured
        if self.config.computeExclusionRadius:
            midFiber = detectorMap.fiberId[len(detectorMap.fiberId) // 2]
            dispersion = detectorMap.getDispersionAtCenter(midFiber)  # nm/pixel
            minExclusionRadius = self.config.makePsfCandidates.kernelSize * dispersion
            exclusionRadius = max(self.readLineList.config.exclusionRadius, minExclusionRadius)
            self.log.info(
                "Using readLineList.exclusionRadius = %.3f nm (dispersion=%.4f nm/pixel, kernelSize=%d)",
                exclusionRadius,
                dispersion,
                self.config.makePsfCandidates.kernelSize,
            )

        groups = []  # Candidates from each exposure
        referenceExposure = None
        nextId = 1  # Each per-visit catalog gets its own ids starting from 1; renumber to be unique overall
        adjustedDetectorMaps = []

        for exposure, pfsConfig in zip(exposures, pfsConfigs):
            visitDetectorMap = self.adjustDetectorMapForVisit(exposure, pfsConfig, detectorMap, arm)
            adjustedDetectorMaps.append(visitDetectorMap)

            refLines = self.readLineList.run(
                visitDetectorMap, exposure.getMetadata(), exclusionRadius=exclusionRadius, arm=arm or None
            )
            if self.config.doExcludeNearInvisible:
                radius = exclusionRadius
                if radius is None:
                    radius = self.readLineList.config.exclusionRadius
                numExcluded = excludeNearBrighterInvisibleLines(refLines, radius)
                self.log.info(
                    "Visit %d: excluded %d lines with a brighter NOT_VISIBLE line nearby",
                    exposure.visitInfo.id,
                    numExcluded,
                )
            if len(refLines) == 0:
                self.log.warn("No reference lines for visit %d; skipping", exposure.visitInfo.id)
                continue
            catalog = self.centroidLines.measureCatalog(
                exposure, refLines, visitDetectorMap, pfsConfig, seed=exposure.visitInfo.id
            )
            good = selectGoodSources(catalog, self.badLineStatus)
            selected = catalog[good].copy(deep=True)
            separation = self.measureLitFiberSeparation(pfsConfig, visitDetectorMap)
            isDense = separation < self.config.makePsfCandidates.kernelSize
            self.log.info(
                "Visit %d: %d/%d line measurements selected as PSF candidates; %s exposure "
                "(median separation of lit fibers: %.1f pixels)",
                exposure.visitInfo.id,
                len(selected),
                len(catalog),
                "dense" if isDense else "sparse",
                separation,
            )
            if len(selected) == 0:
                continue
            for record in selected:
                record.setId(nextId)
                nextId += 1

            if self.config.attachDummyWcs:
                exposure.setWcs(self.makeDummyWcs(exposure))
            if referenceExposure is None:
                referenceExposure = exposure

            candidates = self.makePsfCandidates.run(selected, exposure)
            halfWidth, threshold = getNeighborMaskParameters(self.config, isDense)
            maskNeighboringFibers(
                candidates.psfCandidates,
                candidates.goodStarCat,
                visitDetectorMap,
                refLines,
                exposure.getBBox().getHeight(),
                halfWidth,
                self.config.neighborMaskHalfHeight,
                threshold,
                log=self.log,
            )
            groups.append(
                Struct(
                    candidates=candidates.psfCandidates,
                    catalog=candidates.goodStarCat,
                    isDense=isDense,
                    visit=exposure.visitInfo.id,
                )
            )

        if referenceExposure is not None:
            self.limitDenseCandidates(groups, seed=referenceExposure.visitInfo.id)
        allCandidates = []
        goodStarCat = SourceCatalog(self.centroidLines.schema)
        for group in groups:
            allCandidates.extend(group.candidates)
            goodStarCat.extend(group.catalog, deep=True)
        numExposures = len(groups)

        if referenceExposure is None or not allCandidates:
            raise RuntimeError("No usable PSF candidates found in any input exposure")

        reserveConfig = self.reserve.config
        reserved = np.concatenate(
            [
                selectReserved(group.catalog, group.visit, reserveConfig.fraction, reserveConfig.seed)
                for group in groups
            ]
        )
        self.reserve.markSources(goodStarCat, reserved)
        psfCandidateList: List = [cand for cand, isReserved in zip(allCandidates, reserved) if not isReserved]
        maxCandidates = self.psfDeterminer.config.maxCandidates
        if self.config.candidateRowBins is not None and len(psfCandidateList) > maxCandidates:
            select = selectEvenlyInRows(
                np.array([cand.getYCenter() for cand in psfCandidateList]),
                maxCandidates,
                self.config.candidateRowBins,
                seed=referenceExposure.visitInfo.id,
            )
            self.log.info(
                "Selected %d/%d candidates spread evenly over %d bins in rows",
                select.sum(),
                len(psfCandidateList),
                self.config.candidateRowBins,
            )
            psfCandidateList = [cand for cand, use in zip(psfCandidateList, select) if use]
        self.log.info(
            "Sending %d/%d candidates (from %d exposures) to PSF determiner",
            len(psfCandidateList),
            len(allCandidates),
            numExposures,
        )

        selectedIds = {cand.getSource().getId() for cand in psfCandidateList}
        psf, cellSet = self.psfDeterminer.determinePsf(referenceExposure, psfCandidateList, self.metadata)
        if self.config.doRejectOutliers:
            psf, cellSet, psfCandidateList = self.rejectOutliers(
                referenceExposure, psfCandidateList, psf, cellSet
            )
        usedIds = {cand.getSource().getId() for cand in psfCandidateList}
        visits = np.concatenate([np.full(len(group.catalog), group.visit, dtype=int) for group in groups])
        candidateTable = makeCandidateTable(goodStarCat, visits, reserved, selectedIds, usedIds)
        size = psf.computeShape(psf.getAveragePosition()).getDeterminantRadius()
        if not np.isfinite(size):
            raise RuntimeError(f"Fitted PSF ({arm}{spectrograph}) has a non-finite size")
        self.log.info("Fitted PSF (%s%s) size: %f pixels", arm, spectrograph, size)

        return Struct(
            psf=psf,
            cellSet=cellSet,
            usedCatalog=goodStarCat,
            allCandidates=allCandidates,
            adjustedDetectorMaps=adjustedDetectorMaps,
            candidates=candidateTable,
        )

    def rejectOutliers(self, exposure: ExposureF, candidates: List, psf, cellSet) -> tuple:
        """Reject candidates that the PSF model doesn't fit, and refit

        Each candidate is compared with the PSF model using the full
        variance (`compareCandidateToModel`). Candidates with a reduced chi^2
        more than ``outlierFactor`` times the median are rejected (at most
        ``outlierMaxFraction`` of them, the worst), and the PSF is refit, for
        up to ``outlierMaxIter`` iterations or until there are no outliers.

        Parameters
        ----------
        exposure : `lsst.afw.image.ExposureF`
            Reference exposure for the PSF determiner.
        candidates : `list` of `lsst.meas.algorithms.PsfCandidate`
            Candidates used for the fit.
        psf : `lsst.afw.detection.Psf`
            PSF fitted to ``candidates``.
        cellSet : `lsst.afw.math.SpatialCellSet` or `None`
            Cell set from the PSF determiner.

        Returns
        -------
        psf : `lsst.afw.detection.Psf`
            Fitted PSF, after rejection.
        cellSet : `lsst.afw.math.SpatialCellSet` or `None`
            Cell set from the PSF determiner.
        candidates : `list` of `lsst.meas.algorithms.PsfCandidate`
            Candidates used for the final fit.
        """
        badMask = exposure.mask.getPlaneBitMask(
            [plane for plane in self.config.outlierMaskPlanes if plane in exposure.mask.getMaskPlaneDict()]
        )
        numRejected = 0
        for iteration in range(self.config.outlierMaxIter):
            reducedChi2 = np.full(len(candidates), np.nan)
            for ii, cand in enumerate(candidates):
                comparison = compareCandidateToModel(psf, cand, badMask)
                if comparison is not None:
                    reducedChi2[ii] = comparison.reducedChi2
            outliers = selectOutliers(reducedChi2, self.config.outlierFactor, self.config.outlierMaxFraction)
            numOutliers = int(outliers.select.sum())
            if numOutliers == 0:
                self.log.info(
                    "Outlier rejection iteration %d: no candidates with reduced chi^2 > %.1f "
                    "(%.1f times the median, %.2f; maximum %.1f)",
                    iteration,
                    outliers.threshold,
                    self.config.outlierFactor,
                    outliers.median,
                    np.nanmax(reducedChi2) if np.any(np.isfinite(reducedChi2)) else np.nan,
                )
                break
            flux = np.array([candidateFlux(cand) for cand in candidates])
            self.log.info(
                "Outlier rejection iteration %d: rejecting %d/%d candidates with reduced chi^2 > %.1f "
                "(%.1f times the median, %.2f; rejected range %.1f to %.1f, median flux %.3g vs %.3g)",
                iteration,
                numOutliers,
                len(candidates),
                outliers.threshold,
                self.config.outlierFactor,
                outliers.median,
                np.min(reducedChi2[outliers.select]),
                np.max(reducedChi2[outliers.select]),
                np.nanmedian(flux[outliers.select]),
                np.nanmedian(flux[~outliers.select]),
            )
            numRejected += numOutliers
            candidates = [cand for cand, reject in zip(candidates, outliers.select) if not reject]
            psf, cellSet = self.psfDeterminer.determinePsf(exposure, candidates, self.metadata)
        self.metadata["numOutliersRejected"] = numRejected
        return psf, cellSet, candidates

    def measureLitFiberSeparation(self, pfsConfig: PfsConfig | None, detectorMap: DetectorMap) -> float:
        """Measure the median separation between adjacent lit fibers

        The lit fibers are those that would be centroided, i.e., those
        selected by the ``centroidLines.selectFibers`` subtask (or all fibers
        in the ``detectorMap``, if there is no ``pfsConfig``).

        Parameters
        ----------
        pfsConfig : `pfs.datamodel.PfsConfig` or `None`
            Top-end fiber configuration.
        detectorMap : `pfs.drp.stella.DetectorMap`
            Mapping of fiberId,wavelength to x,y.

        Returns
        -------
        separation : `float`
            Median separation (pixels) between the traces of adjacent lit
            fibers, at the middle row of the detector; infinite if there are
            fewer than two lit fibers.
        """
        selected = None if pfsConfig is None else self.centroidLines.selectFibers.run(pfsConfig).fiberId
        return measureLitFiberSeparation(detectorMap, selected)

    def limitDenseCandidates(self, groups: List[Struct], seed: int = 0) -> None:
        """Limit the number of candidates from dense exposures

        If there are candidates from both dense and sparse exposures, the
        candidates from the dense exposures are randomly subsampled so that
        there are at most ``config.denseCandidateRatio`` times as many as from
        the sparse exposures.

        Parameters
        ----------
        groups : `list` of `lsst.pipe.base.Struct`
            Candidates from each exposure, with elements ``candidates``
            (`list` of `lsst.meas.algorithms.PsfCandidate`), ``catalog``
            (`lsst.afw.table.SourceCatalog`, aligned with ``candidates``) and
            ``isDense`` (`bool`). Modified in-place.
        seed : `int`, optional
            Seed for the random number generator.
        """
        ratio = self.config.denseCandidateRatio
        numSparse = sum(len(group.candidates) for group in groups if not group.isDense)
        numDense = sum(len(group.candidates) for group in groups if group.isDense)
        if ratio is None or numSparse == 0 or numDense == 0:
            return
        maxDense = int(round(ratio * numSparse))
        if numDense <= maxDense:
            return

        rng = np.random.default_rng(seed)
        keep = np.zeros(numDense, dtype=bool)
        keep[rng.choice(numDense, size=maxDense, replace=False)] = True
        start = 0
        for group in groups:
            if not group.isDense:
                continue
            select = keep[start : start + len(group.candidates)]
            start += len(group.candidates)
            group.candidates = [cand for cand, use in zip(group.candidates, select) if use]
            group.catalog = group.catalog[select].copy(deep=True)
        self.log.info(
            "Using %d/%d candidates from dense exposures (%.2f times the %d from sparse exposures)",
            maxDense,
            numDense,
            ratio,
            numSparse,
        )

    def adjustDetectorMapForVisit(
        self, exposure: ExposureF, pfsConfig: PfsConfig, detectorMap: DetectorMap, arm: str
    ) -> DetectorMap:
        """Adjust the calib detectorMap to this specific visit

        The calib detectorMap may come from a different visit than
        ``exposure``, and the slit/optics can drift between visits, so we
        measure lines against it and fit a low-order correction specific to
        this exposure.

        Parameters
        ----------
        exposure : `lsst.afw.image.ExposureF`
            Exposure to adjust the detectorMap for.
        pfsConfig : `pfs.datamodel.PfsConfig`
            Top-end fiber configuration for this exposure.
        detectorMap : `pfs.drp.stella.DetectorMap`
            Starting-point (calib) detectorMap.
        arm : `str`
            Spectrograph arm in use (``b``, ``r``, ``n``, ``m``).

        Returns
        -------
        detectorMap : `pfs.drp.stella.DetectorMap`
            detectorMap adjusted to this exposure.
        """
        # Use the full (unfiltered) line list for this bootstrap pass, to maximise the training set
        # for the geometric fit; override our own (possibly nonzero) exclusion radius for this call only.
        refLines = self.readLineList.run(detectorMap, exposure.getMetadata(), exclusionRadius=0.0, arm=arm)
        arcLines = self.centroidLines.run(
            exposure, refLines, detectorMap, pfsConfig, seed=exposure.visitInfo.id
        )

        adjusted = self.adjustDetectorMap.run(
            detectorMap, arcLines, arm, exposure.visitInfo, seed=exposure.visitInfo.id
        )
        self.log.info(
            "Visit %d: adjusted detectorMap xRms=%.4f yRms=%.4f pixels (%d/%d lines used)",
            exposure.visitInfo.id,
            adjusted.xRms,
            adjusted.yRms,
            adjusted.selection.sum(),
            len(adjusted.selection),
        )
        return adjusted.detectorMap

    def selectGoodSources(self, catalog: SourceCatalog) -> np.ndarray:
        """Select sources suitable for use as PSF candidates

        See the module-level `selectGoodSources` function.
        """
        return selectGoodSources(catalog, self.badLineStatus)

    def makeDummyWcs(self, exposure: ExposureF):
        """Construct a trivial, synthetic pixel-scale Wcs

        PFS exposures have no real (celestial) Wcs, but some ``psfDeterminer``
        implementations (e.g. ``piff``) unconditionally query the exposure's
        pixel scale. We attach a synthetic tangent-plane Wcs with exactly
        ``config.dummyPixelScale`` arcsec/pixel (no rotation), purely so that
        query succeeds; its sky position is arbitrary and not meaningful.

        Parameters
        ----------
        exposure : `lsst.afw.image.ExposureF`
            Exposure for which to construct a Wcs.

        Returns
        -------
        wcs : `lsst.afw.geom.SkyWcs`
            Synthetic Wcs.
        """
        center = geom.Point2D(exposure.getBBox().getCenter())
        crval = geom.SpherePoint(0.0 * geom.degrees, 0.0 * geom.degrees)
        cdMatrix = afwGeom.makeCdMatrix(scale=self.config.dummyPixelScale * geom.arcseconds)
        return afwGeom.makeSkyWcs(center, crval, cdMatrix)


class FitImagePsfQaConnections(PipelineTaskConnections, dimensions=("instrument", "arm", "spectrograph")):
    """Connections for FitImagePsfQaTask"""

    exposures = InputConnection(
        name="calexp",
        doc="Calibrated exposures (from ReduceExposureTask, with scattered light subtracted), one per "
        "visit, with different fibers lit",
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
        name="detectorMap_imagePsf",
        doc="detectorMap adjusted to each individual visit, as produced by FitImagePsfTask",
        storageClass="DetectorMap",
        dimensions=("instrument", "visit", "arm", "spectrograph"),
        multiple=True,
    )
    psf = InputConnection(
        name="imagePsf_candidate",
        doc="Fitted PSF to assess",
        storageClass="Psf",
        dimensions=("instrument", "arm", "spectrograph"),
        isCalibration=True,
    )
    candidates = InputConnection(
        name="imagePsfCandidates",
        doc="PSF candidates, with what became of each in the fit, as produced by FitImagePsfTask",
        storageClass="DataFrame",
        dimensions=("instrument", "arm", "spectrograph"),
    )
    qualityPlot = OutputConnection(
        name="imagePsfQualityPlot",
        doc="PSF fit quality QA figure (chi2 distributions, stacked residual, sample stamps)",
        storageClass="Plot",
        dimensions=("instrument", "arm", "spectrograph"),
    )
    spatialPlot = OutputConnection(
        name="imagePsfSpatialPlot",
        doc="PSF spatial variation QA figure (image mosaic, FWHM map, ellipticity map)",
        storageClass="Plot",
        dimensions=("instrument", "arm", "spectrograph"),
    )
    residuals = OutputConnection(
        name="imagePsfResidual",
        doc="Exposure with every line used to fit the PSF subtracted, as an end-to-end sanity check",
        storageClass="Exposure",
        dimensions=("instrument", "visit", "arm", "spectrograph"),
        multiple=True,
    )

    def __init__(self, *, config=None):
        super().__init__(config=config)
        if config is not None and not config.doUseFitCandidates:
            del self.candidates


class FitImagePsfQaConfig(PipelineTaskConfig, pipelineConnections=FitImagePsfQaConnections):
    """Configuration for FitImagePsfQaTask"""

    doUseFitCandidates = Field(
        dtype=bool,
        default=True,
        doc="Use the candidates of the fit (the imagePsfCandidates from FitImagePsfTask)? Otherwise, the "
        "candidates are rebuilt here, which doesn't reproduce the fit's selection (limiting the number of "
        "candidates, and rejecting outliers), so the 'used' candidates include some that weren't used.",
    )

    readLineList = ConfigurableField(target=ReadLineListTask, doc="Read line lists")
    centroidLines = ConfigurableField(target=CentroidLinesTask, doc="Find and measure isolated line images")
    makePsfCandidates = ConfigurableField(target=MakePsfCandidatesTask, doc="Make PSF candidates")
    reserve = ConfigurableField(
        target=ReserveSourcesTask, doc="Reserve some sources for an independent used-vs-held-out check"
    )
    badLineStatus = Field(
        dtype=str,
        default="NOT_VISIBLE,BLEND,SUSPECT,REJECTED",
        doc="Comma-separated ReferenceLineStatus names that disqualify a line from use in these QA checks",
    )
    # The masking of neighboring fibers should match FitImagePsfConfig, so the candidates are the same.
    neighborMaskHalfWidth = Field(
        dtype=float, default=3.0, doc="Half-width (pixels, cross-dispersion) of the neighbor-fiber mask box"
    )
    neighborMaskHalfHeight = Field(
        dtype=float, default=5.0, doc="Half-height (pixels, dispersion direction) of the neighbor-fiber mask"
    )
    neighborPeakThreshold = Field(
        dtype=float, default=3.0, doc="Signal-to-noise threshold for masking a neighboring fiber's line"
    )
    doMaskSparseNeighbors = Field(
        dtype=bool,
        default=True,
        doc="In sparse exposures, mask every neighboring (unlit) fiber's arc lines in a stamp, without "
        "requiring a significant peak? The unlit fibers carry a little of the arc light (of order 2% of "
        "the peak), which is too faint to detect in an individual stamp, but contaminates the fit.",
    )
    sparseNeighborMaskHalfWidth = Field(
        dtype=float,
        default=2.0,
        doc="Half-width (pixels, cross-dispersion) of the box masked around a neighboring fiber's arc line "
        "in sparse exposures, if doMaskSparseNeighbors. Narrower than neighborMaskHalfWidth, to preserve "
        "more of the candidate's own wings, as the light in the unlit fibers is faint.",
    )
    doExcludeNearInvisible = Field(
        dtype=bool,
        default=True,
        doc="Exclude lines that have a brighter NOT_VISIBLE line within the exclusion radius? Some very "
        "bright lines are flagged NOT_VISIBLE (e.g., because they saturate), which the exclusion zone "
        "otherwise ignores.",
    )
    computeExclusionRadius = Field(
        dtype=bool,
        default=True,
        doc="Automatically use (for this Task's own calls to readLineList.run only, without modifying "
        "readLineList.config, which may be frozen under pipetask) the greater of the configured "
        "readLineList.exclusionRadius and a value computed from makePsfCandidates.kernelSize and the "
        "detectorMap's dispersion, matching FitImagePsfTask's own behaviour. Set False to use "
        "readLineList.exclusionRadius as configured, with no automatic minimum.",
    )
    goodPixelMaskPlanes = ListField(
        dtype=str,
        default=["BAD", "CR", "INTRP", "SAT", "SUSPECT", "NO_DATA"],
        doc="Mask planes excluded from the residual/chi2 calculations (matches Piff's zeroWeightMaskBits)",
    )
    maxChi2Sample = Field(dtype=int, default=1500, doc="Maximum number of candidates to compute chi2 for")
    minStackFraction = Field(
        dtype=float,
        default=0.1,
        doc="Minimum fraction of the stacked stamps in which a pixel must be unmasked for it to be shown in "
        "the stacked residual (otherwise it would show only the few unmasked stamps, which is misleading)",
    )
    numSampleStamps = Field(dtype=int, default=36, doc="Number of individual residual stamps to display")
    gridNx = Field(dtype=int, default=7, doc="Number of grid points (x) for the spatial-variation figure")
    gridNy = Field(dtype=int, default=8, doc="Number of grid points (y) for the spatial-variation figure")
    gridMargin = Field(dtype=float, default=60.0, doc="Margin (pixels) to keep grid points from the edge")
    rngSeed = Field(dtype=int, default=0, doc="Seed for sampling/reservation random numbers")

    def setDefaults(self):
        super().setDefaults()
        # Must match the kernelSize the psf being assessed was actually fit with (FitImagePsfConfig's
        # own default); if that's been customized in the fitting pipeline, customize this to match.
        self.makePsfCandidates.kernelSize = DEFAULT_KERNEL_SIZE


class FitImagePsfQaTask(PipelineTask):
    """Quality-assurance diagnostics for a PSF fitted by FitImagePsfTask

    Kept as a separate, downstream task (rather than folded into
    `FitImagePsfTask` itself) since it's purely diagnostic: it re-measures
    the same isolated arc lines used for fitting (now against the
    already visit-adjusted detectorMaps that task produced) and compares them
    to the already-fitted PSF, rather than redoing the (expensive) fit.
    """

    ConfigClass = FitImagePsfQaConfig
    _DefaultName = "fitImagePsfQa"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.makeSubtask("readLineList")
        self.makeSubtask("centroidLines")
        self.makeSubtask("makePsfCandidates")
        aliases = self.centroidLines.schema.getAliasMap()
        aliases.set("slot_Shape", self.centroidLines.shapeName)
        aliases.set("slot_PsfFlux", self.centroidLines.photometryName)
        self.makeSubtask(
            "reserve",
            columnName="calib_psf",
            schema=self.centroidLines.schema,
            doc="Reserved for an independent used-vs-held-out QA check",
        )
        self.badLineStatus = ReferenceLineStatus.fromNames(
            *(name.strip() for name in self.config.badLineStatus.split(","))
        )

    def runQuantum(
        self,
        butler: QuantumContext,
        inputRefs: InputQuantizedConnection,
        outputRefs: OutputQuantizedConnection,
    ):
        # Match inputs and outputs explicitly by visit: the residuals must be
        # written to the visit they came from.
        exposureRefs = sorted(inputRefs.exposures, key=lambda ref: ref.dataId["visit"])
        visits = [ref.dataId["visit"] for ref in exposureRefs]
        pfsConfigRefs = {ref.dataId["visit"]: ref for ref in inputRefs.pfsConfigs}
        detectorMapRefs = {ref.dataId["visit"]: ref for ref in inputRefs.detectorMaps}
        residualRefs = {ref.dataId["visit"]: ref for ref in outputRefs.residuals}
        arm = exposureRefs[0].dataId.arm.name

        exposures = [butler.get(ref) for ref in exposureRefs]
        pfsConfigs = [butler.get(pfsConfigRefs[vv]) for vv in visits]
        detectorMaps = [butler.get(detectorMapRefs[vv]) for vv in visits]
        psf = butler.get(inputRefs.psf)
        candidates = butler.get(inputRefs.candidates) if self.config.doUseFitCandidates else None

        outputs = self.run(exposures, pfsConfigs, detectorMaps, psf, arm=arm, candidates=candidates)
        butler.put(outputs.qualityPlot, outputRefs.qualityPlot)
        butler.put(outputs.spatialPlot, outputRefs.spatialPlot)
        for vv, residual in zip(visits, outputs.residuals):
            butler.put(residual, residualRefs[vv])
        return outputs

    def run(
        self,
        exposures: Iterable[ExposureF],
        pfsConfigs: Iterable[PfsConfig],
        detectorMaps: Iterable[DetectorMap],
        psf,
        arm: str | None = None,
        candidates: pd.DataFrame | None = None,
    ) -> Struct:
        """Build QA products for a fitted PSF

        If the fit's ``candidates`` are provided, the candidates are limited to
        those that were used in the fit or reserved from it, so the
        diagnostics are for the fit's own candidates; otherwise, every
        candidate that isn't reserved is treated as used.

        Parameters
        ----------
        exposures : iterable of `lsst.afw.image.ExposureF`
            The same calibrated exposures used to fit ``psf``.
        pfsConfigs : iterable of `pfs.datamodel.PfsConfig`
            Top-end fiber configuration for each exposure, aligned 1:1 with
            ``exposures``.
        detectorMaps : iterable of `pfs.drp.stella.DetectorMap`
            Per-visit adjusted detectorMap for each exposure (aligned 1:1),
            as produced by `FitImagePsfTask`.
        psf : `lsst.afw.detection.Psf`
            Fitted PSF to assess.
        arm : `str`, optional
            Spectrograph arm in use (``b``, ``r``, ``n``, ``m``); required if the
            line list depends on the arm (e.g., for sky lines).
        candidates : `pandas.DataFrame`, optional
            The fit's candidates, from `FitImagePsfTask` (see
            `makeCandidateTable`).

        Returns
        -------
        qualityPlot, spatialPlot : `matplotlib.figure.Figure`
            QA figures.
        residuals : `list` of `lsst.afw.image.ExposureF`
            Per-visit exposures with every used line subtracted.
        """
        exposures = list(exposures)
        pfsConfigs = list(pfsConfigs)
        detectorMaps = list(detectorMaps)
        rng = np.random.RandomState(self.config.rngSeed)

        exclusionRadius = None  # None means: leave readLineList.config.exclusionRadius as configured
        if self.config.computeExclusionRadius:
            detMap0 = detectorMaps[0]
            midFiber = detMap0.fiberId[len(detMap0.fiberId) // 2]
            dispersion = detMap0.getDispersionAtCenter(midFiber)
            minExclusionRadius = self.config.makePsfCandidates.kernelSize * dispersion
            exclusionRadius = max(self.readLineList.config.exclusionRadius, minExclusionRadius)
            self.log.info("Using readLineList.exclusionRadius = %.3f nm", exclusionRadius)

        allCandidates: List = []
        goodStarCat = SourceCatalog(self.centroidLines.schema)
        nextId = 1
        residuals = []
        reservedList = []
        fitCandidates = candidates  # The name "candidates" is reused below

        for exposure, pfsConfig, detectorMap in zip(exposures, pfsConfigs, detectorMaps):
            refLines = self.readLineList.run(
                detectorMap, exposure.getMetadata(), exclusionRadius=exclusionRadius, arm=arm
            )
            if self.config.doExcludeNearInvisible:
                radius = exclusionRadius
                if radius is None:
                    radius = self.readLineList.config.exclusionRadius
                excludeNearBrighterInvisibleLines(refLines, radius)
            visitCandidates: List = []
            if len(refLines) > 0:
                catalog = self.centroidLines.measureCatalog(
                    exposure, refLines, detectorMap, pfsConfig, seed=exposure.visitInfo.id
                )
                good = selectGoodSources(catalog, self.badLineStatus)
                selected = catalog[good].copy(deep=True)
                for record in selected:
                    record.setId(nextId)
                    nextId += 1
                if len(selected) > 0:
                    candidates = self.makePsfCandidates.run(selected, exposure)
                    selectedFibers = None
                    if pfsConfig is not None:
                        selectedFibers = self.centroidLines.selectFibers.run(pfsConfig).fiberId
                    separation = measureLitFiberSeparation(detectorMap, selectedFibers)
                    isDense = separation < self.config.makePsfCandidates.kernelSize
                    halfWidth, threshold = getNeighborMaskParameters(self.config, isDense)
                    maskNeighboringFibers(
                        candidates.psfCandidates,
                        candidates.goodStarCat,
                        detectorMap,
                        refLines,
                        exposure.getBBox().getHeight(),
                        halfWidth,
                        self.config.neighborMaskHalfHeight,
                        threshold,
                        log=self.log,
                    )
                    visitCandidates = candidates.psfCandidates
                    visitCatalog = candidates.goodStarCat
                    if fitCandidates is None:
                        visitReserved = selectReserved(
                            visitCatalog,
                            exposure.visitInfo.id,
                            self.reserve.config.fraction,
                            self.reserve.config.seed,
                        )
                    else:
                        status = self.matchFitCandidates(visitCatalog, exposure.visitInfo.id, fitCandidates)
                        keep = status.used | status.reserved
                        visitCandidates = [cand for cand, use in zip(visitCandidates, keep) if use]
                        visitCatalog = visitCatalog[keep].copy(deep=True)
                        visitReserved = status.reserved[keep]
                    allCandidates.extend(visitCandidates)
                    goodStarCat.extend(visitCatalog, deep=True)
                    reservedList.append(visitReserved)
            else:
                self.log.warn("No reference lines for visit %d", exposure.visitInfo.id)

            residuals.append(self.buildResidualExposure(exposure, psf, visitCandidates))

        if not allCandidates:
            raise RuntimeError("No usable candidates found for PSF QA")

        # The same lines are reserved as for the fit (provided the reserve configs match, or the fit's
        # candidates were provided)
        reserved = np.concatenate(reservedList)
        self.reserve.markSources(goodStarCat, reserved)

        diagnostics = self.computeDiagnostics(psf, allCandidates, goodStarCat, reserved, rng)
        qualityPlot = self.makeQualityPlot(diagnostics)
        spatialPlot = self.makeSpatialPlot(psf, exposures[0].getBBox(), rng)

        return Struct(qualityPlot=qualityPlot, spatialPlot=spatialPlot, residuals=residuals)

    def matchFitCandidates(self, catalog: SourceCatalog, visit: int, fitCandidates: pd.DataFrame) -> Struct:
        """Match candidates with those of the fit

        Candidates are matched by visit, fiberId and wavelength.

        Parameters
        ----------
        catalog : `lsst.afw.table.SourceCatalog`
            Line measurements of the candidates for this visit.
        visit : `int`
            Visit of the candidates.
        fitCandidates : `pandas.DataFrame`
            The fit's candidates, from `FitImagePsfTask` (see
            `makeCandidateTable`).

        Returns
        -------
        used, reserved : `numpy.ndarray` of `bool`
            Whether each candidate was used in the fit, or reserved from it.
            Candidates that don't match any of the fit's are neither.
        """
        catalog = catalog.copy(deep=True)  # Contiguous, for column access
        fit = fitCandidates[fitCandidates["visit"] == visit]
        lookup = {
            (int(ff), float(wl)): (bool(uu), bool(rr))
            for ff, wl, uu, rr in zip(fit["fiberId"], fit["wavelength"], fit["used"], fit["reserved"])
        }
        flags = [
            lookup.get((int(ff), float(wl))) for ff, wl in zip(catalog["fiberId"], catalog["wavelength"])
        ]
        numMatched = sum(ff is not None for ff in flags)
        if numMatched < len(fit):
            self.log.warning(
                "Visit %d: matched only %d/%d of the fit's candidates", visit, numMatched, len(fit)
            )
        used = np.array([ff is not None and ff[0] for ff in flags], dtype=bool)
        reserved = np.array([ff is not None and ff[1] for ff in flags], dtype=bool)
        self.log.info(
            "Visit %d: %d used and %d reserved of %d candidates match the fit's",
            visit,
            used.sum(),
            reserved.sum(),
            len(catalog),
        )
        return Struct(used=used, reserved=reserved)

    def buildResidualExposure(self, exposure: ExposureF, psf, candidates: List) -> ExposureF:
        """Subtract every candidate line from a copy of the exposure

        Parameters
        ----------
        exposure : `lsst.afw.image.ExposureF`
            Exposure to subtract from (not modified).
        psf : `lsst.afw.detection.Psf`
            Fitted PSF to subtract.
        candidates : `list` of `lsst.meas.algorithms.PsfCandidate`
            Candidates (lines) to subtract, from this exposure.

        Returns
        -------
        residual : `lsst.afw.image.ExposureF`
            Exposure with every candidate line subtracted.
        """
        residual = exposure.maskedImage.clone()
        detectedBit = residual.mask.getPlaneBitMask("DETECTED")
        imageBBox = residual.getBBox()

        numSubtracted = 0
        numSkipped = 0
        for cand in candidates:
            xc, yc = cand.getXCenter(), cand.getYCenter()
            if not (np.isfinite(xc) and np.isfinite(yc)):
                numSkipped += 1
                continue
            try:
                stampBBox = psf.computeImage(geom.Point2D(xc, yc)).getBBox()
                stampBBox.clip(imageBBox)
                if stampBBox.isEmpty():
                    numSkipped += 1
                    continue
                residual.mask[stampBBox].array[:] |= detectedBit
                measAlg.subtractPsf(psf, residual, xc, yc)
                numSubtracted += 1
            except Exception as exc:
                self.log.debug("candidate at (%s,%s) could not be subtracted: %s", xc, yc, exc)
                numSkipped += 1
        self.log.info(
            "Visit %d: subtracted %d candidates, skipped %d", exposure.visitInfo.id, numSubtracted, numSkipped
        )

        residualExposure = makeExposure(residual)
        residualExposure.setDetector(exposure.getDetector())
        residualExposure.getInfo().setVisitInfo(exposure.getInfo().getVisitInfo())
        return residualExposure

    def computeDiagnostics(self, psf, candidates: List, catalog: SourceCatalog, reserved, rng) -> Struct:
        """Compute per-candidate chi2 and stacked/sample residual stamps

        Does the model subtraction manually (not via ``measAlg.subtractPsf``)
        so that: (1) the comparison is restricted to exactly the footprint
        used for fitting (reusing each candidate's own cached, already
        neighbor-masked stamp) rather than the determiner's internal "natural"
        draw size (which, for an oversampled model, can be considerably
        larger and pulls in unrelated, far-field neighbor-fiber
        contamination); and (2) it stays honest about which pixels were
        actually masked during fitting.

        Parameters
        ----------
        psf : `lsst.afw.detection.Psf`
            Fitted PSF.
        candidates : `list` of `lsst.meas.algorithms.PsfCandidate`
            All candidates (aligned 1:1 with ``catalog``).
        catalog : `lsst.afw.table.SourceCatalog`
            Catalog aligned 1:1 with ``candidates``.
        reserved : `numpy.ndarray` of `bool`
            True for candidates held out as an independent check.
        rng : `numpy.random.RandomState`
            Random number generator for subsampling.

        Returns
        -------
        diagnostics : `lsst.pipe.base.Struct`
            ``candX``, ``candY``, ``candChi2``, ``candFlux``, ``reserved``
            (arrays, one per candidate), ``stampSize``, ``stackedResidual``
            (2D array), ``sampleStamps``, ``sampleReserved`` (lists).
        """
        numCand = len(candidates)
        stampSize = self.config.makePsfCandidates.kernelSize
        goodPixelMaskBits = list(self.config.goodPixelMaskPlanes)

        usedIdx = np.flatnonzero(~reserved)
        reservedIdx = np.flatnonzero(reserved)
        sampleUsed = rng.choice(usedIdx, size=min(self.config.maxChi2Sample, len(usedIdx)), replace=False)
        chiIdx = np.concatenate([sampleUsed, reservedIdx])
        rng.shuffle(chiIdx)

        candX = np.full(numCand, np.nan)
        candY = np.full(numCand, np.nan)
        candChi2 = np.full(numCand, np.nan)
        candFlux = np.array(catalog["flux_instFlux"], dtype=float)

        stackSum = np.zeros((stampSize, stampSize))
        stackCount = np.zeros((stampSize, stampSize))
        numStacked = 0
        sampleStamps = []
        sampleReserved = []
        sampleSlots = set(
            rng.choice(chiIdx, size=min(self.config.numSampleStamps, len(chiIdx)), replace=False).tolist()
        )

        badBit = Mask.getPlaneBitMask(goodPixelMaskBits)
        for i in chiIdx:
            cand = candidates[i]
            candX[i], candY[i] = cand.getXCenter(), cand.getYCenter()
            comparison = compareCandidateToModel(psf, cand, badBit)
            if comparison is None:
                self.log.debug("candidate %d: could not compare to model", i)
                continue
            candChi2[i] = comparison.reducedChi2
            chiImage = comparison.chi

            if not reserved[i]:
                valid = np.isfinite(chiImage)
                stackSum[valid] += chiImage[valid]
                stackCount[valid] += 1
                numStacked += 1
            if i in sampleSlots:
                sampleStamps.append(chiImage.copy())
                sampleReserved.append(bool(reserved[i]))

        for i, cand in enumerate(candidates):
            if np.isnan(candX[i]):
                candX[i] = cand.getXCenter()
                candY[i] = cand.getYCenter()

        stackedResidual = stackResiduals(stackSum, stackCount, numStacked, self.config.minStackFraction)

        return Struct(
            candX=candX,
            candY=candY,
            candChi2=candChi2,
            candFlux=candFlux,
            reserved=reserved,
            stampSize=stampSize,
            stackedResidual=stackedResidual,
            sampleStamps=np.array(sampleStamps) if sampleStamps else np.zeros((0, stampSize, stampSize)),
            sampleReserved=np.array(sampleReserved, dtype=bool),
        )

    def makeQualityPlot(self, diag: Struct) -> Figure:
        """Build the fit-quality QA figure

        Parameters
        ----------
        diag : `lsst.pipe.base.Struct`
            As returned by `computeDiagnostics`.

        Returns
        -------
        fig : `matplotlib.figure.Figure`
        """
        candChi2, candReserved = diag.candChi2, diag.reserved
        candX, candY, candFlux = diag.candX, diag.candY, diag.candFlux
        stackedResidual = diag.stackedResidual
        sampleStamps, sampleReserved = diag.sampleStamps, diag.sampleReserved

        fig = Figure(figsize=(16, 9), layout="constrained")
        fig.suptitle("FitImagePsfTask QA: fit quality", fontweight="bold")
        gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.3])

        ax = fig.add_subplot(gs[0, 0])
        valid = np.isfinite(candChi2)
        used, resv = valid & ~candReserved, valid & candReserved
        if valid.sum() > 0:
            bins = np.linspace(0, np.nanpercentile(candChi2[valid], 99), 60)
            ax.hist(candChi2[used], bins=bins, alpha=0.6, density=True, label=f"used (n={used.sum()})")
            ax.hist(candChi2[resv], bins=bins, alpha=0.6, density=True, label=f"reserved (n={resv.sum()})")
            ax.axvline(1.0, color="k", linestyle=":", linewidth=1, label="chi2=1")
            ax.legend(fontsize="small")
        ax.set_xlabel("reduced chi2 (per candidate)")
        ax.set_ylabel("density")
        ax.set_title("Residual chi2: used vs. held-out")

        ax = fig.add_subplot(gs[0, 1])
        cx, cy = np.nanmedian(candX), np.nanmedian(candY)
        radius = np.hypot(candX - cx, candY - cy)
        ax.scatter(radius[used], candChi2[used], s=4, alpha=0.3, rasterized=True, label="used")
        ax.scatter(radius[resv], candChi2[resv], s=6, alpha=0.6, rasterized=True, label="reserved")
        if valid.sum() > 0:
            ax.set_ylim(0, np.nanpercentile(candChi2[valid], 99))
        ax.set_xlabel("distance from median position (pixels)")
        ax.set_ylabel("reduced chi2")
        ax.legend(fontsize="small")
        ax.set_title("chi2 vs. detector position")

        ax = fig.add_subplot(gs[0, 2])
        fluxValid = valid & np.isfinite(candFlux) & (candFlux > 0)
        fu, fr = fluxValid & ~candReserved, fluxValid & candReserved
        ax.scatter(candFlux[fu], candChi2[fu], s=4, alpha=0.3, rasterized=True, label="used")
        ax.scatter(candFlux[fr], candChi2[fr], s=6, alpha=0.6, rasterized=True, label="reserved")
        if fluxValid.sum() > 10:
            order = np.argsort(candFlux[fluxValid])
            sortedFlux = candFlux[fluxValid][order]
            sortedChi2 = candChi2[fluxValid][order]
            edges = np.quantile(sortedFlux, np.linspace(0, 1, 11))
            centers, medians = [], []
            for lo, hi in zip(edges[:-1], edges[1:]):
                sel = (sortedFlux >= lo) & (sortedFlux <= hi)
                if sel.sum() > 0:
                    centers.append(np.median(sortedFlux[sel]))
                    medians.append(np.median(sortedChi2[sel]))
            ax.plot(centers, medians, color="k", linewidth=2, label="running median")
        if fluxValid.sum() > 0:
            ax.set_xscale("log")
        if valid.sum() > 0:
            ax.set_ylim(0, np.nanpercentile(candChi2[valid], 99))
        ax.set_xlabel("line flux (instrumental)")
        ax.set_ylabel("reduced chi2")
        ax.legend(fontsize="small")
        ax.set_title("chi2 vs. line flux (brighter-fatter check)")

        ax = fig.add_subplot(gs[1, 0])
        if np.any(np.isfinite(stackedResidual)):
            vmax = np.nanpercentile(np.abs(stackedResidual), 99)
            # Pixels masked in most stamps are NaN: show them in gray, distinct from zero (white)
            cmap = matplotlib.colormaps["RdBu_r"].copy()
            cmap.set_bad("0.6")
            im = ax.imshow(stackedResidual, cmap=cmap, vmin=-vmax, vmax=vmax, origin="lower")
            fig.colorbar(im, ax=ax, label="mean chi (data-model)/sigma", fraction=0.046, pad=0.04)
        ax.set_title("Stacked residual (mean chi; gray: mostly masked)")
        ax.set_xlabel("stamp x (pixel)")
        ax.set_ylabel("stamp y (pixel)")

        ax = fig.add_subplot(gs[1, 1:])
        n = len(sampleStamps)
        if n > 0:
            ncols = int(np.ceil(np.sqrt(n)))
            nrows = int(np.ceil(n / ncols))
            size = sampleStamps.shape[1]
            mosaic = np.full((nrows * size, ncols * size), np.nan)
            for i in range(n):
                r, c = divmod(i, ncols)
                mosaic[r * size:(r + 1) * size, c * size:(c + 1) * size] = sampleStamps[i]
            im = ax.imshow(mosaic, cmap="RdBu_r", vmin=-5, vmax=5, origin="lower")
            for i in range(n):
                r, c = divmod(i, ncols)
                if sampleReserved[i]:
                    ax.add_patch(
                        Rectangle(
                            (c * size, r * size), size, size, fill=False, edgecolor="lime", linewidth=1.5
                        )
                    )
            fig.colorbar(im, ax=ax, label="chi", fraction=0.046, pad=0.04)
        ax.set_title(f"Sample residual stamps (chi; green border = held-out, n={n})")
        ax.set_xticks([])
        ax.set_yticks([])

        return fig

    def makeSpatialPlot(self, psf, bbox: geom.Box2I, rng) -> Figure:
        """Build the spatial-variation QA figure

        Parameters
        ----------
        psf : `lsst.afw.detection.Psf`
            Fitted PSF.
        bbox : `lsst.geom.Box2I`
            Detector bounding box to sample across.
        rng : `numpy.random.RandomState`
            Unused (reserved for future use); kept for signature symmetry.

        Returns
        -------
        fig : `matplotlib.figure.Figure`
        """
        width, height = bbox.getWidth(), bbox.getHeight()
        nx, ny = self.config.gridNx, self.config.gridNy
        margin = self.config.gridMargin
        gridXEdges = np.linspace(margin, width - margin, nx)
        gridYEdges = np.linspace(margin, height - margin, ny)

        gridFwhmX = np.full((ny, nx), np.nan)
        gridFwhmY = np.full((ny, nx), np.nan)
        gridE1 = np.full((ny, nx), np.nan)
        gridE2 = np.full((ny, nx), np.nan)
        gridImages = None

        for iy, yy in enumerate(gridYEdges):
            for ix, xx in enumerate(gridXEdges):
                point = geom.Point2D(xx, yy)
                try:
                    shape = psf.computeShape(point)
                    ixx, iyy, ixy = shape.getIxx(), shape.getIyy(), shape.getIxy()
                    gridFwhmX[iy, ix] = 2.3548200450309493 * np.sqrt(ixx)
                    gridFwhmY[iy, ix] = 2.3548200450309493 * np.sqrt(iyy)
                    gridE1[iy, ix] = (ixx - iyy) / (ixx + iyy)
                    gridE2[iy, ix] = 2 * ixy / (ixx + iyy)
                except Exception as exc:
                    self.log.debug("computeShape failed at (%s,%s): %s", xx, yy, exc)
                try:
                    image = psf.computeImage(point)
                    array = image.array
                    if gridImages is None:
                        gridImages = np.full((ny, nx) + array.shape, np.nan)
                    if array.shape == gridImages.shape[2:]:
                        gridImages[iy, ix] = array
                except Exception as exc:
                    self.log.debug("computeImage failed at (%s,%s): %s", xx, yy, exc)

        fig = Figure(figsize=(14, 9), layout="constrained")
        fig.suptitle("FitImagePsfTask QA: spatial variation", fontweight="bold")
        gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1])

        ax = fig.add_subplot(gs[:, 0])
        if gridImages is not None:
            stampH, stampW = gridImages.shape[2:]
            mosaic = np.full((ny * stampH, nx * stampW), np.nan)
            for iy in range(ny):
                for ix in range(nx):
                    img = gridImages[iy, ix]
                    if np.all(np.isfinite(img)):
                        peak = np.nanmax(img)
                        if peak > 0:
                            img = img / peak
                    mosaic[(ny - 1 - iy) * stampH:(ny - iy) * stampH, ix * stampW:(ix + 1) * stampW] = img
            im = ax.imshow(mosaic, cmap="viridis", origin="lower")
            fig.colorbar(im, ax=ax, label="normalized amplitude", fraction=0.03, pad=0.02)
        ax.set_title(f"PSF image across the detector ({nx}x{ny} grid, peak-normalized)")
        ax.set_xticks([])
        ax.set_yticks([])

        ax = fig.add_subplot(gs[0, 1])
        fwhm = np.sqrt(gridFwhmX * gridFwhmY)
        im = ax.pcolormesh(gridXEdges, gridYEdges, fwhm, cmap="viridis", shading="nearest")
        fig.colorbar(im, ax=ax, label="FWHM (pixels, geometric mean of x,y)", fraction=0.046, pad=0.04)
        ax.set_xlim(0, width)
        ax.set_ylim(0, height)
        ax.set_xlabel("x (pixel)")
        ax.set_ylabel("y (pixel)")
        ax.set_title("PSF size across the detector")

        ax = fig.add_subplot(gs[1, 1])
        e = np.hypot(gridE1, gridE2)
        theta = 0.5 * np.arctan2(gridE2, gridE1)
        scale = 2500.0
        xx, yy = np.meshgrid(gridXEdges, gridYEdges)
        dx = scale * e * np.cos(theta)
        dy = scale * e * np.sin(theta)
        ax.quiver(
            xx, yy, dx, dy, e, cmap="magma", angles="xy", scale_units="xy", scale=1,
            headwidth=0, headlength=0, headaxislength=0, pivot="mid",
        )
        sc = ax.scatter(xx, yy, c=e, cmap="magma", s=10)
        fig.colorbar(sc, ax=ax, label="|e| = sqrt(e1^2+e2^2)", fraction=0.046, pad=0.04)
        ax.set_xlim(0, width)
        ax.set_ylim(0, height)
        ax.set_xlabel("x (pixel)")
        ax.set_ylabel("y (pixel)")
        ax.set_title("PSF ellipticity across the detector (whisker length/color = |e|)")

        return fig
