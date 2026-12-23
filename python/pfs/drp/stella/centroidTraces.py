from typing import Dict, List, Optional

import numpy as np

from lsst.pex.config import Config, Field, ListField
from lsst.pipe.base import Task
from lsst.afw.detection import Psf
from lsst.afw.display import Display

from pfs.datamodel import FiberStatus
from pfs.drp.stella.traces import findTracePeaks, centroidPeak, TracePeak, extractTraceData
from pfs.drp.stella.images import convolveImage
from .DetectorMapContinued import DetectorMap
from .arcLine import ArcLineSet
from .centroidBias import TracePeakCorrection, getPsfCandidateRowRange
from .centroidLines import CentroidLinesConfig
from .referenceLine import ReferenceLineSource, ReferenceLineStatus
from .utils.psf import CENTROID_FWHM, fwhmToSigma, makeGaussianPsf

import lsstDebug

__all__ = ("CentroidTracesConfig", "CentroidTracesTask", "tracesToLines")


class CentroidTracesConfig(Config):
    """Configuration for CentroidLinesTask"""
    fwhmCol = Field(
        dtype=float,
        default=CENTROID_FWHM,
        doc="FWHM (pixels) for smoothing columns, for both peak-finding and centroiding; should match "
        "CentroidLinesConfig.fwhm for consistency between line and trace centroids",
    )
    fwhmRow = Field(dtype=float, default=5.0, doc="FWHM (pixels) for smoothing rows")
    kernelSize = Field(dtype=float, default=4.0, doc="Size of convolution kernel (sigma)")
    mask = ListField(dtype=str, default=["CR", "BAD", "NO_DATA"], doc="Mask planes to ignore")
    threshold = Field(dtype=float, default=10.0, doc="Signal-to-noise threshold for trace")
    searchRadius = Field(dtype=float, default=3.0, doc="Radius about the expected peak to search")
    traceSpectralError = Field(
        dtype=float, default=5.0, doc="Error in the spectral dimension to give trace centroids (pixels)"
    )
    doCorrectPsf = Field(
        dtype=bool,
        default=True,
        doc="Correct the trace centroids to the frame of the arc line peaks (which the detectorMap uses), "
        "using the PSF model? If set, a PSF model is required, and failure to correct is an error.",
    )
    psfNumFibers = Field(
        dtype=int, default=30, doc="Number of fibers in the grid for calculating the PSF correction"
    )
    psfNumRows = Field(
        dtype=int, default=20, doc="Number of rows in the grid for calculating the PSF correction"
    )
    psfNumPhases = Field(
        dtype=int,
        default=4,
        doc="Number of sub-pixel phases in y over which to average the line peak for the PSF correction",
    )
    psfGridMargin = Field(
        dtype=int,
        default=20,
        doc="Margin from the top and bottom of the detector for the grid for the PSF correction (pixels)",
    )
    psfRestrictRows = Field(
        dtype=bool,
        default=True,
        doc="Restrict the PSF correction to the rows covered by the PSF model's candidates (if known), "
        "holding it constant beyond them? The PSF model is extrapolated beyond its candidates.",
    )
    psfMaxCoreNegativity = Field(
        dtype=float,
        default=0.02,
        optional=True,
        doc="Maximum negative pixel value in the core of the PSF model, relative to its peak, for the PSF "
        "correction; where the PSF model is more negative, it is unreliable and the correction is "
        "interpolated from elsewhere. None means no limit.",
    )
    psfMaxCorrection = Field(
        dtype=float,
        default=0.2,
        optional=True,
        doc="Maximum absolute PSF correction (pixels); where the correction is larger, the PSF model is "
        "broken (real corrections are a few hundredths of a pixel) and the correction is interpolated from "
        "elsewhere. None means no limit.",
    )


class CentroidTracesTask(Task):
    """Centroid traces on an exposure"""
    ConfigClass = CentroidTracesConfig
    _DefaultName = "centroidTraces"

    def __init__(self, *args, **kwargs):
        Task.__init__(self, *args, **kwargs)
        self.debugInfo = lsstDebug.Info(__name__)

    def run(
        self,
        exposure,
        detectorMap,
        pfsConfig=None,
        psf: Optional[Psf] = None,
        lineConfig: Optional[CentroidLinesConfig] = None,
    ):
        """Centroid traces on an exposure

        The trace centroider measures the peak of a single row of a
        continuum (i.e., the PSF summed over y), while the arc line centroider
        (`CentroidLinesTask`), whose measurements define the detectorMap,
        measures the peak of the 2D image of a line. These differ where the
        PSF's asymmetry in x varies with y. If ``config.doCorrectPsf`` (the
        default), we correct the trace centroids for the difference (see
        `pfs.drp.stella.centroidBias.calculatePsfPeakOffsets`), so they can be
        combined with line measurements; the ``psf`` is then required. Whether
        the correction was applied is recorded in the task metadata as
        ``psfCorrected``.

        Parameters
        ----------
        exposure : `lsst.afw.image.Exposure`
            Arc exposure on which to centroid lines.
        detectorMap : `pfs.drp.stella.DetectorMap`
            Approximate mapping between fiberId,wavelength and x,y.
        pfsConfig : `pfs.datamodel.PfsConfig`, optional
            Top-end fiber configuration.
        psf : `lsst.afw.detection.Psf`, optional
            Model of the PSF of the exposure, for correcting the trace
            centroids to the frame of the line peaks. Required if
            ``config.doCorrectPsf``.
        lineConfig : `CentroidLinesConfig`, optional
            Configuration of the line centroider, for calculating the
            correction. Defaults to the default configuration.

        Returns
        -------
        lines : `ArcLinesSet`
            Measurements of the traces, formatted as a list of lines.

        Raises
        ------
        RuntimeError
            If ``config.doCorrectPsf`` and no ``psf`` is provided, or the
            correction can't be calculated from it.
        """
        convolved = self.convolveImage(exposure)
        with np.errstate(invalid="ignore", divide="ignore"):
            convolved.image.array /= np.sqrt(convolved.variance.array)
        traces = self.findTracePeaks(convolved, detectorMap, pfsConfig)
        self.centroidTraces(exposure.maskedImage, traces)
        self.log.info("Measured %d centroids for %d traces",
                      sum((len(tt)) for tt in traces.values()), len(traces))

        lines = tracesToLines(detectorMap, traces, self.config.traceSpectralError)
        self.flagBadTraces(lines, detectorMap)
        # Record which frame the traces are in: the trace peaks are not interchangeable with the line peaks
        self.metadata["psfCorrected"] = False
        if self.config.doCorrectPsf:
            if psf is None:
                raise RuntimeError(
                    "No PSF model provided for correcting trace centroids to the line frame; "
                    "certify an imagePsf, or set centroidTraces.doCorrectPsf=False"
                )
            self.correctPsf(lines, psf, detectorMap, lineConfig)

        return lines

    def correctPsf(
        self,
        lines: ArcLineSet,
        psf: Psf,
        detectorMap: DetectorMap,
        lineConfig: Optional[CentroidLinesConfig] = None,
    ) -> Optional[TracePeakCorrection]:
        """Correct trace centroids to the frame of the line peaks

        The correction (line peak minus trace peak) is calculated from the
        PSF model on a grid of fibers and rows, and interpolated.

        Parameters
        ----------
        lines : `ArcLineSet`
            Trace measurements; modified in-place.
        psf : `lsst.afw.detection.Psf`
            Model of the PSF of the exposure.
        detectorMap : `pfs.drp.stella.DetectorMap`
            Mapping of fiberId,wavelength to x,y.
        lineConfig : `CentroidLinesConfig`, optional
            Configuration of the line centroider. Defaults to the default
            configuration.

        Returns
        -------
        correction : `pfs.drp.stella.centroidBias.TracePeakCorrection`
            Correction that was applied, or `None` if there are no traces.

        Raises
        ------
        RuntimeError
            If the correction can't be calculated (e.g., the PSF model is
            nowhere reliable).
        """
        if len(lines) == 0:
            return None
        if lineConfig is None:
            lineConfig = CentroidLinesConfig()
        fiberId = np.unique(lines.fiberId).astype(np.int32)
        rowRange = getPsfCandidateRowRange(psf) if self.config.psfRestrictRows else None
        try:
            correction = TracePeakCorrection.fromPsf(
                psf,
                detectorMap,
                numFibers=self.config.psfNumFibers,
                numRows=self.config.psfNumRows,
                margin=self.config.psfGridMargin,
                fiberId=fiberId,
                numPhases=self.config.psfNumPhases,
                rowRange=rowRange,
                maxCoreNegativity=self.config.psfMaxCoreNegativity,
                maxCorrection=self.config.psfMaxCorrection,
                footprintHeight=lineConfig.footprintHeight,
                footprintWidth=lineConfig.footprintWidth,
                centroidControl=lineConfig.centroider.makeControl(),
                centroidPsf=makeGaussianPsf(lineConfig.fwhm, lineConfig.kernelSize),
                peakSearch=lineConfig.peakSearch,
                traceFwhm=self.config.fwhmCol,
            )
        except RuntimeError as exc:
            raise RuntimeError(f"Unable to correct trace centroids to the line frame: {exc}") from exc
        if correction.numInvalid > 0:
            self.log.info(
                "PSF correction: replaced %d/%d grid points where the PSF model is unreliable "
                "(candidate rows: %s)",
                correction.numInvalid,
                correction.dx.size,
                "unknown" if rowRange is None else f"{rowRange[0]:.0f} to {rowRange[1]:.0f}",
            )
        dx = correction(lines.fiberId, lines.y)
        # Preserve the column type: functions taking x,y arrays (e.g., DetectorModel.pixelsToDetector)
        # require them to be of the same type.
        lines.data["x"] = (lines.x + dx).astype(lines.x.dtype)
        self.log.info(
            "Corrected trace centroids to the line frame using the PSF: median %.4f, rms %.4f, "
            "range %.4f to %.4f pix",
            np.median(dx),
            np.std(dx),
            np.min(dx),
            np.max(dx),
        )
        self.metadata["psfCorrected"] = True
        self.metadata["psfCorrectionMedian"] = float(np.median(dx))
        self.metadata["psfCorrectionRms"] = float(np.std(dx))
        self.metadata["psfCorrectionNumInvalid"] = int(correction.numInvalid)
        self.metadata["psfCorrectionNumGrid"] = int(correction.dx.size)
        return correction

    def convolveImage(self, exposure):
        """Convolve image by Gaussian kernel

        Parameters
        ----------
        exposure : `lsst.afw.image.Exposure`
            Image to convolve.

        Returns
        -------
        convolved : `lsst.afw.image.MaskedImage`
            Convolved image.
        """
        convolvedImage = convolveImage(exposure.maskedImage, self.config.fwhmCol, self.config.fwhmRow)
        if self.debugInfo.displayConvolved:
            Display(frame=1).mtv(convolvedImage)

        return convolvedImage

    def findTracePeaks(self, maskedImage, detectorMap, pfsConfig=None):
        """Find peaks for each trace

        Parameters
        ----------
        maskedImage : `lsst.afw.image.MaskedImage`
            Signal-to-noise image.
        detectorMap : `pfs.drp.stella.DetectorMap`
            Approximate mapping between fiberId,wavelength and x,y.
        pfsConfig : `pfs.datamodel.PfsConfig`, optional
            Top-end fiber configuration.

        Returns
        -------
        tracePeaks : `dict` [`int`: `list` of `pfs.drp.stella.TracePeak`]
            Peaks for each trace, indexed by fiberId.
        """
        fiberId = None
        if pfsConfig is not None:
            select = pfsConfig.getSelection(fiberId=detectorMap.fiberId, fiberStatus=FiberStatus.GOOD)
            fiberId = pfsConfig.fiberId[select]
        badBitMask = maskedImage.mask.getPlaneBitMask(self.config.mask)
        tracePeaks = findTracePeaks(maskedImage, detectorMap, self.config.threshold, self.config.searchRadius,
                                    badBitMask, fiberId)
        if self.debugInfo.plotPeaks:
            display = Display(frame=1)
            display.mtv(maskedImage)
            for ff in tracePeaks:
                with display.Buffering():
                    for pp in tracePeaks[ff]:
                        display.dot("+", pp.peak, pp.row)

        return tracePeaks

    def centroidTraces(self, maskedImage, tracePeaks):
        """Measure the centroids for peaks in each trace

        The centroid for each peak is updated with the measured value.

        Parameters
        ----------
        maskedImage : `lsst.afw.image.MaskedImageF`
            Image on which to measure centroids.
        tracePeaks : `dict` [`int`: `list` of `pfs.drp.stella.TracePeak`]
            Peaks for each trace, indexed by fiberId.
        """
        badBitmask = maskedImage.mask.getPlaneBitMask(self.config.mask)
        psfSigma = fwhmToSigma(self.config.fwhmCol)
        for ff in tracePeaks:
            for pp in tracePeaks[ff]:
                centroidPeak(pp, maskedImage, psfSigma, badBitmask)
        if self.debugInfo.plotCentroids:
            import matplotlib.pyplot as plt
            for ff in tracePeaks:
                plt.plot([pp.peak for pp in tracePeaks[ff]], [pp.row for pp in tracePeaks[ff]], 'k.')
            plt.show()

    def flagBadTraces(self, lines: ArcLineSet, detectorMap: DetectorMap) -> None:
        """Flag bad traces

        A trace is bad if it is further from the expected position than the
        search radius.

        Parameters
        ----------
        lines : `ArcLineSet`
            Line measurements, treating every trace row with a centroid as a
            line.
        detectorMap : `pfs.drp.stella.DetectorMap`
            Mapping of fiberId,wavelength to x,y.
        """
        expect = detectorMap.getXCenter(lines.fiberId.astype(np.int32), lines.y.astype(float))
        isBad = np.abs(lines.x - expect) > self.config.searchRadius
        if np.any(isBad):
            lines.flag[isBad] = True
            self.log.info("%d/%d trace centroids are outside the search radius", np.sum(isBad), len(lines))


def tracesToLines(detectorMap: DetectorMap, traces: Dict[int, List[TracePeak]],
                  spectralError: float) -> ArcLineSet:
    """Convert traces to lines

    Well, they're not really lines, but we have measurements on where the
    traces are in x, so that will allow us to fit some distortion
    parameters. If there aren't any lines, we won't be able to update the
    wavelength solution much, but we're probably working with a quartz so
    that doesn't matter.

    Trace measurements in the line list may be distinguished as having the
    ``description == "Trace"``.

    Parameters
    ----------
    detectorMap : `pfs.drp.stella.DetectorMap`
        Mapping of fiberId,wavelength to x,y.
    traces : `dict` mapping `int` to `list` of `pfs.drp.stella.TracePeak`
        Measured peak positions for each row, indexed by (identified)
        fiberId. These are only used if we don't have lines.
    spectralError : `float`
        Error in spectral dimension (pixels) to give lines.

    Returns
    -------
    lines : `pfs.drp.stella.ArcLineSet`
        Line measurements, treating every trace row with a centroid as a
        line.
    """
    lines = []
    data = extractTraceData(traces)
    for fiberId in data:
        dd = data[fiberId]
        num = len(dd)
        nan = np.full(num, np.nan, dtype=float)
        lines.append(ArcLineSet.fromColumns(
            fiberId=np.full(num, fiberId, dtype=int),
            wavelength=detectorMap.findWavelength(fiberId, dd[:, 0].astype(np.float32)),
            x=dd[:, 1],
            y=dd[:, 0],
            xErr=dd[:, 2],
            yErr=np.full(num, spectralError, dtype=float),
            xx=nan,
            yy=nan,
            xy=nan,
            flux=dd[:, 3],
            fluxErr=dd[:, 4],
            fluxNorm=nan,
            flag=np.full(num, False, dtype=bool),
            status=np.full(num, ReferenceLineStatus.GOOD, dtype=int),
            description=["Trace"]*num,
            transition=np.full(num, "UNKNOWN", dtype=str),
            source=np.full(num, ReferenceLineSource.NONE, dtype=int),
        ))
    return ArcLineSet.fromMultiple(*lines)
