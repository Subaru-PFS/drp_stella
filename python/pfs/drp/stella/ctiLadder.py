"""Arc exposure-time ladders, for measuring charge-transfer inefficiency (CTI)

The b and r CCDs lose charge to traps in the parallel transfer and release it
into later rows, which shifts faint lines away from the amplifier (PIPE2D-2069).
An arc "ladder" (the same lamp and fibers at several exposure times) measures
this directly: each isolated line's centroid in each exposure is compared with
its centroid in the exposure where it is brightest (where the CTI shift is
negligible), after removing each exposure's drift (a plane in x,y fit to bright
lines).

`MeasureCtiLadderTask` measures the ladders, and writes the measurements with
the stamps around each line (in the exposure and its reference), for fitting
trap models (`pfs.drp.stella.fitCti.FitCtiTask`). The centroider emulates
`CentroidLinesTask` (trace subtraction, Gaussian smoothing, parabola).

The exposures should be ISR-processed without the CTI correction (or, to
check the correction, with it, when the fit should find no traps).
"""

from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
from astropy.table import Table, vstack
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks

from lsst.afw.cameraGeom import ReadoutCorner
from lsst.afw.image import Exposure
from lsst.pex.config import ConfigurableField, Field, ListField
from lsst.pipe.base import (
    NoWorkFound,
    PipelineTask,
    PipelineTaskConfig,
    PipelineTaskConnections,
    QuantumContext,
    Struct,
)
from lsst.pipe.base.connectionTypes import Input as InputConnection
from lsst.pipe.base.connectionTypes import Output as OutputConnection
from lsst.pipe.base.connectionTypes import PrerequisiteInput as PrerequisiteConnection
from lsst.pipe.base.connections import InputQuantizedConnection, OutputQuantizedConnection

from .DetectorMapContinued import DetectorMap
from .readLineList import ReadLineListTask
from .referenceLine import ReferenceLineStatus

__all__ = (
    "MeasureCtiLadderConfig",
    "MeasureCtiLadderTask",
    "centroid1d",
    "lineStatistics",
    "processStamps",
    "assembledTransfers",
    "STAMP_HALF_ROWS",
    "STAMP_HALF_COLUMNS",
    "SUM_HALF_COLUMNS",
    "TRACE_HALF",
)

# Stamps and the centroider; these define the format of the measurements
STAMP_HALF_ROWS = 45  # half-height of the stamps (rows)
STAMP_HALF_COLUMNS = 3  # half-width of the stamps (columns)
SUM_HALF_COLUMNS = 2  # half-width of the columns summed for the spectrum
TRACE_HALF = 35  # half-width of the running median that models the trace (continuum)
CENTROID_SIGMA = 2.9 / (2 * np.sqrt(2 * np.log(2)))  # Gaussian smoothing before centroiding (pix)
PEAK_SEARCH = 3  # search for the peak within this many rows of the line
FLUX_HALF = 4  # half-height of the rows summed for the line flux
MOMENT_HALF = 6  # half-height of the rows used for the first moment


def centroid1d(spectra: np.ndarray, middle: int, traces: Optional[np.ndarray] = None) -> np.ndarray:
    """Centroid of lines in trace-summed stamps, emulating CentroidLinesTask

    Parameters
    ----------
    spectra : `numpy.ndarray`, shape ``(N, rows)``
        Spectra (stamps summed over columns).
    middle : `int`
        Row about which to search for the line peak.
    traces : `numpy.ndarray`, shape ``(N, rows)``, optional
        Trace (continuum) to subtract: the running median of ``spectra``, which
        is computed if not given.

    Returns
    -------
    centroid : `numpy.ndarray`, shape ``(N,)``
        Centroid of each line, in rows relative to ``middle``; NaN if the
        peak can't be centroided.
    """
    if traces is None:
        traces = median_filter(spectra, size=(1, 2 * TRACE_HALF + 1), mode="nearest")
    smoothed = gaussian_filter1d(spectra - traces, CENTROID_SIGMA, axis=1, mode="nearest")
    window = smoothed[:, middle - PEAK_SEARCH : middle + PEAK_SEARCH + 1]
    peak = middle - PEAK_SEARCH + np.argmax(window, axis=1)
    peak = np.clip(peak, 1, spectra.shape[1] - 2)
    index = np.arange(len(spectra))
    below, here, above = smoothed[index, peak - 1], smoothed[index, peak], smoothed[index, peak + 1]
    denominator = below - 2 * here + above
    with np.errstate(divide="ignore", invalid="ignore"):
        offset = np.where(denominator < 0, 0.5 * (below - above) / denominator, np.nan)
    return peak - middle + offset


def lineStatistics(stamps: np.ndarray) -> Dict[str, np.ndarray]:
    """Centroid, first moment and flux of lines in stamps centred on them

    Parameters
    ----------
    stamps : `numpy.ndarray`, shape ``(N, rows, columns)``
        Stamps (electrons), centred on the lines.

    Returns
    -------
    centroid : `numpy.ndarray`, shape ``(N,)``
        Centroid of each line (rows relative to the middle of the stamp).
    moment : `numpy.ndarray`, shape ``(N,)``
        First moment of each line (rows relative to the middle of the stamp).
    flux : `numpy.ndarray`, shape ``(N,)``
        Flux of each line (electrons).
    """
    middle = stamps.shape[1] // 2
    centre = stamps.shape[2] // 2
    spectra = stamps[:, :, centre - SUM_HALF_COLUMNS : centre + SUM_HALF_COLUMNS + 1].sum(axis=2)
    traces = median_filter(spectra, size=(1, 2 * TRACE_HALF + 1), mode="nearest")
    sub = spectra - traces
    rows = np.arange(-MOMENT_HALF, MOMENT_HALF + 1)
    core = sub[:, middle - MOMENT_HALF : middle + MOMENT_HALF + 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        moment = (core * rows).sum(axis=1) / core.sum(axis=1)
    flux = sub[:, middle - FLUX_HALF : middle + FLUX_HALF + 1].sum(axis=1)
    return dict(centroid=centroid1d(spectra, middle, traces), moment=moment, flux=flux)


def processStamps(
    stamps: np.ndarray,
    transfers: np.ndarray,
    flip: np.ndarray,
    model,
    maxTransfers: np.ndarray,
    invert: bool = False,
    iterations: int = 3,
) -> np.ndarray:
    """Read stamps out through the traps (or, with ``invert``, correct them)

    The stamps are processed side by side, as part of the amplifier they come
    from: the number of transfers of each row is given, and the express blocks
    are set by the number of transfers of the whole amplifier.

    Parameters
    ----------
    stamps : `numpy.ndarray`, shape ``(N, rows, columns)``
        Stamps (electrons), in the detector frame.
    transfers : `numpy.ndarray`, shape ``(N, rows)``
        Number of parallel transfers of each row of each stamp.
    flip : `numpy.ndarray` of `bool`, shape ``(N,)``
        Is the stamp's amplifier read out at the top (so the rows are read in
        reverse order)?
    model : `lsst.obs.pfs.cti.TrapModel`
        Trap model.
    maxTransfers : `numpy.ndarray`, shape ``(N,)``
        Number of transfers of the stamp's amplifier, which is divided into the
        express blocks.
    invert : `bool`, optional
        Correct the stamps, rather than read them out?
    iterations : `int`, optional
        Number of iterations for the correction.

    Returns
    -------
    result : `numpy.ndarray`, shape ``(N, rows, columns)``
        Processed stamps.
    """
    stamps = np.asarray(stamps, dtype=float)
    result = np.empty_like(stamps)
    numRows, numColumns = stamps.shape[1:]
    flip = np.asarray(flip, dtype=bool)
    maxTransfers = np.asarray(maxTransfers, dtype=float)
    for flipped in (False, True):
        for maximum in np.unique(maxTransfers):
            select = (flip == flipped) & (maxTransfers == maximum)
            num = select.sum()
            if num == 0:
                continue
            # Arrange the stamps side by side: (rows, N*columns)
            image = np.ascontiguousarray(stamps[select].transpose(1, 0, 2).reshape(numRows, num * numColumns))
            pixelTransfers = np.repeat(np.asarray(transfers, dtype=float)[select].T, numColumns, axis=1)
            pixelTransfers = np.ascontiguousarray(pixelTransfers)
            if invert:
                model.correct(image, pixelTransfers, flipped, iterations, float(maximum))
            else:
                model.simulate(image, pixelTransfers, flipped, float(maximum))
            result[select] = image.reshape(numRows, num, numColumns).transpose(1, 0, 2)
    return result


def assembledTransfers(detector, ampIndex: int, yy: np.ndarray) -> np.ndarray:
    """Number of parallel transfers of rows of the assembled image

    The number of transfers is the row index in readout order in the raw
    amplifier segment, counting the rows read before the data region (as for
    `lsst.obs.pfs.ctiCorrection.CtiCorrectionTask`).

    Parameters
    ----------
    detector : `lsst.afw.cameraGeom.Detector`
        Detector (of the assembled image).
    ampIndex : `int`
        Index of the amplifier.
    yy : `numpy.ndarray` of `int`
        Rows of the assembled image.

    Returns
    -------
    transfers : `numpy.ndarray` of `float`
        Number of parallel transfers of each row.
    """
    amp = detector[ampIndex]
    box = amp.getBBox()
    raw = amp.getRawBBox()
    data = amp.getRawDataBBox()
    parallel = amp.getRawVerticalOverscanBBox()
    readFirstBelow = not (parallel.getHeight() > 0 and parallel.getMinY() < data.getMinY())
    before = data.getMinY() - raw.getMinY() if readFirstBelow else raw.getMaxY() - data.getMaxY()
    if amp.getReadoutCorner() in (ReadoutCorner.LL, ReadoutCorner.LR):
        return (before + (yy - box.getMinY())).astype(float)
    return (before + (box.getMaxY() - yy)).astype(float)


def ampForColumns(detector, xx: np.ndarray) -> np.ndarray:
    """Index of the amplifier containing each column of the assembled image"""
    index = np.full(len(xx), -1)
    for ii, amp in enumerate(detector):
        box = amp.getBBox()
        index[(xx >= box.getMinX()) & (xx <= box.getMaxX())] = ii
    return index


def robustSelect(values: np.ndarray, clip: float = 5.0) -> np.ndarray:
    """Select values within ``clip`` robust standard deviations of the median"""
    if len(values) == 0:
        return np.zeros(0, dtype=bool)
    median = np.median(values)
    mad = 1.4826 * np.median(np.abs(values - median))
    return np.abs(values - median) < clip * max(mad, 1e-12)


class MeasureCtiLadderConnections(PipelineTaskConnections, dimensions=("instrument", "arm", "spectrograph")):
    """Connections for MeasureCtiLadderTask"""

    exposures = InputConnection(
        name="postISRCCD",
        doc="ISR-processed arc exposures: the same lamp at several exposure times",
        storageClass="Exposure",
        dimensions=("instrument", "visit", "arm", "spectrograph"),
        multiple=True,
        deferLoad=True,
    )
    detectorMap = PrerequisiteConnection(
        name="detectorMap_calib",
        doc="Mapping from fiberId,wavelength to x,y (only used to find the traces and lines)",
        storageClass="DetectorMap",
        dimensions=("instrument", "arm", "spectrograph"),
        multiple=True,
        isCalibration=True,
    )
    ladder = OutputConnection(
        name="ctiLadder",
        doc="Arc-ladder centroid shifts, with the line stamps",
        storageClass="ArrowAstropy",
        dimensions=("instrument", "arm", "spectrograph"),
    )


class MeasureCtiLadderConfig(PipelineTaskConfig, pipelineConnections=MeasureCtiLadderConnections):
    """Configuration for MeasureCtiLadderTask"""

    readLineList = ConfigurableField(target=ReadLineListTask, doc="Read line list")
    minVisits = Field(dtype=int, default=2, doc="Minimum number of exposures in a ladder")
    xSearch = Field(dtype=int, default=8, doc="Search for each trace within this of the detectorMap (pix)")
    ySearch = Field(dtype=int, default=6, doc="Search for each line within this of the detectorMap (pix)")
    detectionThreshold = Field(dtype=float, default=20.0, doc="Line detection threshold (sigma)")
    isolationThreshold = Field(
        dtype=float, default=5.0, doc="Peaks in the data above this significance count against isolation"
    )
    isolationRows = Field(dtype=int, default=12, doc="Lines must be isolated within this many rows")
    isolationFraction = Field(
        dtype=float, default=0.05, doc="Lines are isolated if no neighbour is brighter than this fraction"
    )
    minLinesPerTrace = Field(dtype=int, default=5, doc="Minimum number of lines for a trace to be used")
    positionTolerance = Field(
        dtype=float,
        default=1.5,
        doc="Lines further than this from the detectorMap (after an offset) are dropped (pix)",
    )
    brightFlux = Field(
        dtype=float,
        default=1.0e4,
        doc="Lines brighter than this have negligible CTI shift, so measure the drift (electrons)",
    )
    confirmShift = Field(
        dtype=float, default=0.3, doc="Lines must be within this in the next-longest exposure (pix)"
    )
    confirmFluxFactor = Field(
        dtype=float,
        default=2.0,
        doc="Lines must have the flux expected from the exposure times to within this factor",
    )
    photonScale = Field(
        dtype=float, default=1.5, doc="Centroid error is photonScale/sqrt(flux) (pix electrons^1/2)"
    )
    shiftFloor = Field(dtype=float, default=0.003, doc="Error floor for a centroid shift (pix)")
    minDriftLines = Field(dtype=int, default=10, doc="Bright lines needed to measure an exposure's drift")
    minDriftPlane = Field(
        dtype=int, default=30, doc="Bright lines needed to fit the drift as a plane in x,y (else a constant)"
    )
    maxLines = Field(dtype=int, default=5000, doc="Maximum number of lines per ladder (0: no limit)")
    mask = ListField(
        dtype=str,
        default=["BAD", "SAT", "CR", "NO_DATA", "SUSPECT"],
        doc="Mask planes for bad pixels",
    )
    seed = Field(dtype=int, default=12345, doc="Random number seed, for subsampling the lines")


class MeasureCtiLadderTask(PipelineTask):
    """Measure arc-ladder centroid shifts, for fitting CTI trap models

    The exposures of a camera are grouped into ladders by their lamps (the
    visits' ``lamps``). In each ladder, isolated lines from the line list are
    found in the longest exposure, and confirmed in the next-longest
    (features not where expected, with the expected flux, are cosmic rays).
    Each line's centroid in each exposure in which it is good is measured
    relative to the exposure in which it is brightest, after correcting the
    drift of each exposure relative to the longest.
    """

    ConfigClass = MeasureCtiLadderConfig
    _DefaultName = "measureCtiLadder"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.makeSubtask("readLineList")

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
        arm = outputRefs.ladder.dataId["arm"]
        spectrograph = outputRefs.ladder.dataId["spectrograph"]
        handles = {}
        lamps = {}
        for ref in inputRefs.exposures:
            visit = ref.dataId["visit"]
            handles[visit] = butler.get(ref)
            record = ref.dataId.records["visit"] if ref.dataId.hasRecords() else None
            lamps[visit] = str(getattr(record, "lamps", "") or "")
        detectorMap = butler.get(inputRefs.detectorMap[0])
        outputs = self.run(handles, lamps, detectorMap, arm, spectrograph)
        butler.put(outputs, outputRefs)

    def run(
        self,
        exposures: Dict[int, "Exposure"],
        lamps: Dict[int, str],
        detectorMap: DetectorMap,
        arm: str,
        spectrograph: int,
    ) -> Struct:
        """Measure the ladders of a camera

        Parameters
        ----------
        exposures : `dict` [`int`: `lsst.afw.image.Exposure` or handle]
            ISR-processed arc exposures (or handles to them), indexed by visit.
        lamps : `dict` [`int`: `str`]
            Lamps of each visit, which group the exposures into ladders.
        detectorMap : `pfs.drp.stella.DetectorMap`
            Mapping from fiberId,wavelength to x,y.
        arm : `str`
            Spectrograph arm.
        spectrograph : `int`
            Spectrograph number.

        Returns
        -------
        ladder : `astropy.table.Table`
            Measurements: one row for each line in each exposure other than
            the line's reference. See ``measureLadder``.
        """
        groups: Dict[str, List[int]] = defaultdict(list)
        for visit in exposures:
            groups[lamps.get(visit, "")].append(visit)
        tables = []
        for lampNames, visits in sorted(groups.items()):
            visits = sorted(visits)
            if len(visits) < self.config.minVisits:
                self.log.info("Skipping %s: only %d exposures", lampNames or "unknown lamps", len(visits))
                continue
            loaded = {
                vv: exposures[vv].get() if hasattr(exposures[vv], "get") else exposures[vv] for vv in visits
            }
            name = f"{lampNames or 'lamps'}:{min(visits)}-{max(visits)}"
            table = self.measureLadder(loaded, detectorMap, arm, lampNames, name)
            del loaded
            if table is not None and len(table) > 0:
                tables.append(table)
        if not tables:
            raise NoWorkFound(f"No ladder measurements for {arm}{spectrograph}")
        ladder = vstack(tables, metadata_conflicts="silent")
        ladder.meta = dict(arm=arm, spectrograph=int(spectrograph))
        self.log.info("Measured %d line shifts in %d ladders", len(ladder), len(tables))
        return Struct(ladder=ladder)

    def readReferenceLines(self, exposure: Exposure, detectorMap: DetectorMap, arm: str, lamps: str):
        """Read the reference lines for the lamps in use

        The lamps are taken from the exposure header, or else the visit's
        ``lamps``.
        """
        try:
            return self.readLineList.run(detectorMap=detectorMap, metadata=exposure.getMetadata(), arm=arm)
        except Exception as exc:
            if not lamps:
                raise
            self.log.info("Lamps from the header failed (%s); using %s", exc, lamps)
            config = type(self.config.readLineList)()
            config.update(**self.config.readLineList.toDict())
            config.lightSources = [ll.strip() for ll in lamps.split(",") if ll.strip()]
            return ReadLineListTask(config=config).run(detectorMap=detectorMap, arm=arm)

    def findLines(self, image: np.ndarray, detectorMap: DetectorMap, refLines) -> Table:
        """Find isolated reference lines in the longest exposure

        The x position of each fiber trace is refined from the data (within
        ``xSearch``), and lines are searched for within ``ySearch`` of their
        positions from the detectorMap, after which a common offset in y is
        removed and lines further than ``positionTolerance`` are dropped.

        Parameters
        ----------
        image : `numpy.ndarray`
            Image of the longest exposure.
        detectorMap : `pfs.drp.stella.DetectorMap`
            Mapping from fiberId,wavelength to x,y.
        refLines : `pfs.drp.stella.ReferenceLineSet`
            Reference lines.

        Returns
        -------
        lines : `astropy.table.Table`
            Lines, with ``fiberId``, ``wavelength``, ``row`` and ``column``.
        """
        config = self.config
        height, width = image.shape
        rows = np.arange(height)
        refWavelength = np.asarray(refLines.wavelength, dtype=float)
        refIntensity = np.nan_to_num(np.asarray(refLines.intensity, dtype=float))
        refGood = ((np.asarray(refLines.status) & ReferenceLineStatus.BAD) == 0) & (refIntensity > 0)

        sampleRows = np.arange(STAMP_HALF_ROWS, height - STAMP_HALF_ROWS, 5)
        search = np.arange(-config.xSearch, config.xSearch + 1)
        offsets = np.arange(-SUM_HALF_COLUMNS, SUM_HALF_COLUMNS + 1)
        margin = config.xSearch + STAMP_HALF_COLUMNS + 1
        candidates = []  # (fiberId, wavelength, predicted row, measured row, column)
        traces: List[float] = []
        for fiberId in detectorMap.getFiberId():
            xCenter = np.asarray(detectorMap.getXCenter(int(fiberId)), dtype=float)
            if not np.all(np.isfinite(xCenter)):
                continue
            base = np.round(xCenter).astype(int)
            if base.min() - margin < 0 or base.max() + margin >= width:
                continue
            profile = image[sampleRows[:, None], base[sampleRows][:, None] + search[None, :]].mean(axis=0)
            best = int(np.argmax(profile))
            if best == 0 or best == len(search) - 1:
                continue
            below, here, above = profile[best - 1 : best + 2]
            denominator = below - 2 * here + above
            dx = search[best] + (0.5 * (below - above) / denominator if denominator < 0 else 0.0)
            middle = float(np.median(xCenter) + dx)
            if any(abs(middle - xx) < 2.0 for xx in traces):
                continue  # already have this trace
            columns = np.round(xCenter + dx).astype(int)
            spectrum = image[rows[:, None], columns[:, None] + offsets[None, :]].sum(axis=1)
            sub = spectrum - median_filter(spectrum, size=2 * TRACE_HALF + 1, mode="nearest")
            noise = max(1.4826 * np.median(np.abs(sub - np.median(sub))), 1.0)
            # Peaks in the data, for isolation from lines missing from the line list
            peaks, properties = find_peaks(sub, height=config.isolationThreshold * noise, distance=3)
            heights = properties["peak_heights"]
            predicted = detectorMap.findPoint(
                np.full(len(refWavelength), int(fiberId), dtype=np.int32), refWavelength
            )[:, 1]
            found = []
            for index in np.nonzero(refGood & np.isfinite(predicted))[0]:
                yy = predicted[index]
                if (
                    yy < STAMP_HALF_ROWS + config.ySearch
                    or yy >= height - STAMP_HALF_ROWS - config.ySearch - 1
                ):
                    continue
                near = (np.abs(predicted - yy) <= config.isolationRows) & (np.arange(len(predicted)) != index)
                if np.any(refIntensity[near] > config.isolationFraction * refIntensity[index]):
                    continue
                lo = int(round(yy)) - config.ySearch
                window = sub[lo : lo + 2 * config.ySearch + 1]
                peak = int(np.argmax(window))
                if peak == 0 or peak == len(window) - 1 or window[peak] < config.detectionThreshold * noise:
                    continue
                row = lo + peak
                nearPeaks = (np.abs(peaks - row) <= config.isolationRows) & (np.abs(peaks - row) > 1)
                if np.any(heights[nearPeaks] > config.isolationFraction * window[peak]):
                    continue
                found.append((int(fiberId), float(refWavelength[index]), float(yy), row, int(columns[row])))
            if len(found) < config.minLinesPerTrace:
                continue
            traces.append(middle)
            candidates += found

        lines = Table(
            dict(
                fiberId=np.array([cc[0] for cc in candidates], dtype=int),
                wavelength=np.array([cc[1] for cc in candidates], dtype=float),
                row=np.array([cc[3] for cc in candidates], dtype=int),
                column=np.array([cc[4] for cc in candidates], dtype=int),
            )
        )
        if len(candidates) > 0:
            residual = np.array([cc[3] - cc[2] for cc in candidates])
            yOffset = float(np.median(residual))
            keep = np.abs(residual - yOffset) <= config.positionTolerance
            self.log.info(
                "%d reference lines, %d detected and isolated in %d traces; detectorMap y offset %+.2f pix; "
                "%d within %.1f pix",
                int(refGood.sum()),
                len(candidates),
                len(traces),
                yOffset,
                keep.sum(),
                config.positionTolerance,
            )
            lines = lines[keep]
        if config.maxLines > 0 and len(lines) > config.maxLines:
            rng = np.random.default_rng(config.seed)
            lines = lines[np.sort(rng.choice(len(lines), config.maxLines, replace=False))]
        return lines

    def measureLadder(
        self,
        exposures: Dict[int, Exposure],
        detectorMap: DetectorMap,
        arm: str,
        lamps: str,
        name: str,
    ) -> Optional[Table]:
        """Measure a single ladder

        Parameters
        ----------
        exposures : `dict` [`int`: `lsst.afw.image.Exposure`]
            ISR-processed arc exposures, indexed by visit.
        detectorMap : `pfs.drp.stella.DetectorMap`
            Mapping from fiberId,wavelength to x,y.
        arm : `str`
            Spectrograph arm.
        lamps : `str`
            Lamps of the exposures (if they can't be read from the header).
        name : `str`
            Name of the ladder.

        Returns
        -------
        table : `astropy.table.Table` or `None`
            Measurements: one row for each line in each exposure other than
            the line's reference (the exposure in which it is brightest), with
            columns:

            ``ladder`` (`str`)
                Name of the ladder.
            ``lineId`` (`int`)
                Index of the line in the ladder.
            ``visit``, ``referenceVisit`` (`int`)
                Visit of the measurement, and of its reference.
            ``exptime`` (`float`)
                Exposure time of the measurement (s).
            ``amp`` (`int`)
                Index of the amplifier.
            ``fiberId`` (`int`), ``wavelength`` (`float`)
                Fiber and wavelength (nm) of the line.
            ``row``, ``column`` (`int`)
                Position of the line in the assembled image.
            ``transfers`` (`float`)
                Number of parallel transfers of the line.
            ``maxTransfers`` (`float`)
                Number of parallel transfers of the amplifier (for the express
                blocks).
            ``flip`` (`bool`)
                Is the amplifier read out at the top?
            ``flux``, ``refFlux`` (`float`)
                Flux (electrons) of the line in the exposure and reference.
            ``shift`` (`float`)
                Centroid shift relative to the reference (pix), after
                correcting the drifts.
            ``sigma`` (`float`)
                Error in the centroid shift (pix).
            ``momentShift`` (`float`)
                Shift of the first moment (pix).
            ``stampTransfers`` (`float`, ``(rows,)``)
                Number of parallel transfers of each row of the stamps.
            ``stamp``, ``refStamp`` (`float`, ``(rows, columns)``)
                Stamps (electrons) of the line in the exposure and reference.
        """
        config = self.config
        visits = list(exposures)
        exptime = {visit: exposure.visitInfo.exposureTime for visit, exposure in exposures.items()}
        order = sorted(visits, key=lambda vv: (exptime[vv], vv))
        longest = order[-1]
        self.log.info("Ladder %s: visits %s", name, order)
        detector = exposures[longest].getDetector()
        height, width = exposures[longest].image.array.shape

        refLines = self.readReferenceLines(exposures[longest], detectorMap, arm, lamps)
        lines = self.findLines(exposures[longest].image.array, detectorMap, refLines)
        if len(lines) == 0:
            self.log.warning("No isolated lines in ladder %s", name)
            return None
        lineRows = np.asarray(lines["row"])
        lineColumns = np.asarray(lines["column"])
        numLines = len(lines)

        ampIndex = ampForColumns(detector, lineColumns)
        flip = np.array(
            [
                detector[int(amp)].getReadoutCorner() not in (ReadoutCorner.LL, ReadoutCorner.LR)
                for amp in ampIndex
            ]
        )
        maxTransfers = np.array(
            [detector[int(amp)].getRawBBox().getHeight() - 1 for amp in ampIndex], dtype=float
        )
        stampRows = lineRows[:, None] + np.arange(-STAMP_HALF_ROWS, STAMP_HALF_ROWS + 1)[None, :]
        stampColumns = lineColumns[:, None] + np.arange(-STAMP_HALF_COLUMNS, STAMP_HALF_COLUMNS + 1)[None, :]
        transfers = np.zeros(stampRows.shape)
        for amp in np.unique(ampIndex):
            select = ampIndex == amp
            transfers[select] = assembledTransfers(detector, int(amp), stampRows[select])

        stats = {}
        stamps = {}
        for visit in order:
            exposure = exposures[visit]
            maskPlanes = [pp for pp in config.mask if pp in exposure.mask.getMaskPlaneDict()]
            badPixels = (exposure.mask.array & exposure.mask.getPlaneBitMask(maskPlanes)) != 0
            satPixels = (exposure.mask.array & exposure.mask.getPlaneBitMask("SAT")) != 0
            pixels = exposure.image.array[stampRows[:, :, None], stampColumns[:, None, :]].astype(float)
            bad = badPixels[stampRows[:, :, None], stampColumns[:, None, :]]
            saturated = satPixels[lineRows[:, None], stampColumns].any(axis=1)
            core = bad[:, STAMP_HALF_ROWS - 5 : STAMP_HALF_ROWS + 6, :].any(axis=(1, 2))
            if bad.any():
                fill = np.where(bad, np.nan, pixels)
                with np.errstate(invalid="ignore"):
                    median = np.nanmedian(fill, axis=1, keepdims=True)
                pixels = np.where(bad, np.nan_to_num(median), pixels)
            result = lineStatistics(pixels)
            result["saturated"] = saturated
            result["bad"] = core
            stats[visit] = result
            stamps[visit] = pixels.astype(np.float32)

        # Confirm the lines in the exposure with the next-longest exposure time: features found in the
        # longest exposure that are not at the same place, with the expected flux, in the next are cosmic
        # rays
        confirmed = np.ones(numLines, dtype=bool)
        if len(order) >= 2:
            second = order[-2]
            aa, bb = stats[longest], stats[second]
            expected = aa["flux"] * exptime[second] / exptime[longest]
            with np.errstate(divide="ignore", invalid="ignore"):
                tolerance = np.maximum(
                    config.confirmShift, 5 * config.photonScale / np.sqrt(np.clip(bb["flux"], 1.0, None))
                )
                fluxOk = (bb["flux"] > expected / config.confirmFluxFactor) & (
                    bb["flux"] < expected * config.confirmFluxFactor
                )
            delta = bb["centroid"] - aa["centroid"]
            near = (aa["flux"] > config.brightFlux) & (bb["flux"] > config.brightFlux) & (np.abs(delta) < 1.0)
            offset = float(np.median(delta[near])) if near.sum() >= config.minDriftLines else 0.0
            with np.errstate(invalid="ignore"):
                confirmed = (
                    np.isfinite(aa["centroid"])
                    & np.isfinite(bb["centroid"])
                    & (np.abs(delta - offset) < tolerance)
                    & (fluxOk | aa["saturated"] | bb["saturated"])
                )
            self.log.info(
                "%d of %d lines confirmed in %d (%.0f s) as well as %d (%.0f s); offset %+.3f pix",
                confirmed.sum(),
                numLines,
                second,
                exptime[second],
                longest,
                exptime[longest],
                offset,
            )

        # Drift of each exposure relative to the longest, from lines bright in both (a plane in x, y if
        # there are enough of them, else a constant, else none)
        drift = {longest: np.zeros(numLines)}
        xNorm = (lineColumns - width / 2) / width
        yNorm = (lineRows - height / 2) / height
        design = np.vstack([np.ones(numLines), xNorm, yNorm]).T
        aa = stats[longest]
        for visit in order[:-1]:
            bb = stats[visit]
            use = (
                confirmed
                & (aa["flux"] > config.brightFlux)
                & (bb["flux"] > config.brightFlux)
                & ~aa["saturated"]
                & ~bb["saturated"]
                & ~aa["bad"]
                & ~bb["bad"]
                & np.isfinite(aa["centroid"])
                & np.isfinite(bb["centroid"])
            )
            delta = bb["centroid"] - aa["centroid"]
            keep = use.copy()
            if use.sum() >= config.minDriftLines:
                keep[use] = robustSelect(delta[use])
            if keep.sum() >= config.minDriftPlane:
                coeffs, *_ = np.linalg.lstsq(design[keep], delta[keep], rcond=None)
                drift[visit] = design @ coeffs
            elif keep.sum() >= config.minDriftLines:
                drift[visit] = np.full(numLines, np.median(delta[keep]))
            else:
                self.log.warning(
                    "Only %d lines > %g e- common to %d and %d; no drift correction",
                    keep.sum(),
                    config.brightFlux,
                    visit,
                    longest,
                )
                drift[visit] = np.zeros(numLines)
            self.log.info("Visit %d: drift %+.4f pix (%d lines)", visit, np.median(drift[visit]), keep.sum())

        # Measurements relative to each line's reference (the exposure in which it's brightest)
        columns: Dict[str, list] = defaultdict(list)
        for ii in np.nonzero(confirmed)[0]:
            valid = [
                vv
                for vv in order
                if not stats[vv]["saturated"][ii]
                and not stats[vv]["bad"][ii]
                and np.isfinite(stats[vv]["centroid"][ii])
                and stats[vv]["flux"][ii] > 0
            ]
            if len(valid) < 2:
                continue
            reference = max(valid, key=lambda vv: stats[vv]["flux"][ii])
            ref = stats[reference]
            for visit in valid:
                if visit == reference:
                    continue
                st = stats[visit]
                shift = (st["centroid"][ii] - drift[visit][ii]) - (ref["centroid"][ii] - drift[reference][ii])
                moment = (st["moment"][ii] - drift[visit][ii]) - (ref["moment"][ii] - drift[reference][ii])
                flux, refFlux = float(st["flux"][ii]), float(ref["flux"][ii])
                sigma = np.sqrt(config.shiftFloor**2 + config.photonScale**2 * (1 / flux + 1 / refFlux))
                for key, value in (
                    ("ladder", name),
                    ("lineId", int(ii)),
                    ("visit", int(visit)),
                    ("referenceVisit", int(reference)),
                    ("exptime", float(exptime[visit])),
                    ("amp", int(ampIndex[ii])),
                    ("fiberId", int(lines["fiberId"][ii])),
                    ("wavelength", float(lines["wavelength"][ii])),
                    ("row", int(lineRows[ii])),
                    ("column", int(lineColumns[ii])),
                    ("transfers", float(transfers[ii, STAMP_HALF_ROWS])),
                    ("maxTransfers", float(maxTransfers[ii])),
                    ("flip", bool(flip[ii])),
                    ("flux", flux),
                    ("refFlux", refFlux),
                    ("shift", float(shift)),
                    ("sigma", float(sigma)),
                    ("momentShift", float(moment)),
                    ("stampTransfers", transfers[ii].astype(np.float32)),
                    ("stamp", stamps[visit][ii]),
                    ("refStamp", stamps[reference][ii]),
                ):
                    columns[key].append(value)
        if not columns:
            return None
        table = Table({key: np.array(value) for key, value in columns.items()})
        self.log.info("Ladder %s: %d measurements of %d lines", name, len(table), len(set(columns["lineId"])))
        return table
