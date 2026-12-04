from __future__ import annotations

import itertools
import math
from collections import defaultdict
from collections.abc import Mapping
from typing import ClassVar, Iterable, List, Type, TYPE_CHECKING

import numpy as np
from scipy import ndimage
from lsst.afw.detection import setMaskFromFootprintList
from lsst.afw.image import ExposureF, MaskedImageF
from lsst.ip.isr.isrFunctions import growMasks
from lsst.meas.algorithms import findCosmicRays, FindCosmicRaysConfig, GaussianPsfFactory
from lsst.obs.pfs.utils import getLamps
from lsst.pex.config import Config, ChoiceField, ConfigField, ConfigurableField, DictField, Field, ListField
from lsst.pex.config import RangeField
from lsst.pex.config import makePropertySet
from lsst.pipe.base import PipelineTask, PipelineTaskConfig, PipelineTaskConnections, Struct
from lsst.pipe.base import QuantumContext
from lsst.pipe.base.connectionTypes import Input as InputConnection
from lsst.pipe.base.connectionTypes import Output as OutputConnection
from lsst.pipe.base.connectionTypes import PrerequisiteInput as PrerequisiteConnection
from lsst.pipe.base.connections import InputQuantizedConnection, OutputQuantizedConnection
from lsst.pipe.base.connections import QuantaAdjuster
from pfs.drp.stella.utils.math import robustRms

from .FiberTraceSetContinued import FiberTraceSet
from .SpectrumSetContinued import SpectrumSet
from .repair import PfsRepairTask
from .selectFibers import SelectFibersTask

if TYPE_CHECKING:
    from lsst.daf.butler import Butler, DataCoordinate
    from lsst.afw.image import Exposure, Image, MaskedImage, Mask
    from lsst.afw.detection import Psf
    from pfs.datamodel import PfsConfig
    from .DetectorMapContinued import DetectorMap
    from .fiberProfileSet import FiberProfileSet

__all__ = ("CosmicRayTask", "findSlowProtons")


def findSlowProtons(
    image: np.ndarray,
    variance: np.ndarray,
    crMask: np.ndarray,
    coreThreshold: float,
    linkThreshold: float,
    nSigma: float,
    maxLink: int,
    nGrow: int,
    clean: np.ndarray | None = None,
    minContrast: float = 10.0,
    saturated: np.ndarray | None = None,
    saturationLevel: np.ndarray | float | None = None,
) -> np.ndarray:
    """Find the pixels contaminated by slow protons in a difference image

    Slow protons (and other heavily-ionising events) deposit so much charge
    that the bright parts of their tracks are as wide as the PSF, so the
    morphological CR finder misses them; it usually only flags the narrow
    ends of the track. We use those flagged ends to identify the event, and
    link in the rest of it by hysteresis:

    - seeds: pixels brighter than ``coreThreshold`` lying in a connected
      ``nSigma`` region that either contains at least one CR pixel, or (if
      ``clean`` is provided) whose peak exceeds ``minContrast`` times the
      largest absolute value of ``clean`` within two pixels of the region.
      The latter catches events that the CR finder doesn't flag at all
      (very wide events, and events that are saturated and interpolated in
      ISR), while rejecting residuals of bright features in ``clean``.
      Pixels in ``saturated`` are treated as part of a bright core, whatever
      value ISR interpolated into them, but must pass the same tests (for
      which their value is taken to be ``saturationLevel``);
    - link (unbounded) through connected pixels brighter than
      ``linkThreshold``;
    - link (at most ``maxLink`` steps) through pixels above ``nSigma``;
    - grow the pixels not already in ``crMask`` by ``nGrow`` pixels (so
      that the narrow, already-masked, parts of tracks aren't broadened).

    Bounding the final, faint, link stops the mask leaking along imperfectly
    subtracted spectral traces.

    Parameters
    ----------
    image : `numpy.ndarray`
        Difference image (the exposure minus the clean image), in electrons.
    variance : `numpy.ndarray`
        Variance of ``image``.
    crMask : `numpy.ndarray` of `bool`
        Pixels already identified as cosmic rays.
    coreThreshold : `float`
        Minimum value of a pixel in the bright core of an event.
    linkThreshold : `float`
        Minimum value of a bright pixel linked to the core.
    nSigma : `float`
        Significance threshold for the faint wings of an event.
    maxLink : `int`
        Maximum number of steps to link into the faint wings.
    nGrow : `int`
        Number of pixels by which to grow the pixels not in ``crMask``.
    clean : `numpy.ndarray`, optional
        The clean image (scaled to match ``image``) that was subtracted to
        make ``image``. If not provided, seeds must touch a CR.
    minContrast : `float`
        Minimum ratio of the peak of an event not touching a CR to the
        nearby absolute value of ``clean``.
    saturated : `numpy.ndarray` of `bool`, optional
        Pixels saturated in this exposure but not in all of the exposures
        from which ``clean`` was made (e.g., the saturated parts of a CR).
    saturationLevel : `numpy.ndarray` or `float`, optional
        Saturation level (electrons) of each pixel, or of all pixels: the
        smallest value a saturated pixel can have had. Where it is not
        provided or not finite, ``coreThreshold`` is used.

    Returns
    -------
    protons : `numpy.ndarray` of `bool`
        Pixels contaminated by slow protons.
    """
    connectivity = np.ones((3, 3), dtype=bool)
    with np.errstate(invalid="ignore"):
        sigma = np.sqrt(np.where(variance > 0, variance, np.inf))
        significant = ((image > nSigma*sigma) & np.isfinite(image)) | crMask
        bright = (image > linkThreshold) & significant
        core = (image > coreThreshold) & significant
    if saturated is not None:
        significant |= saturated
        bright |= saturated
        core |= saturated

    # Seeds: bright cores that are connected to an identified CR, or that
    # stand out from the clean image
    labels, num = ndimage.label(significant, structure=connectivity)
    isSeed = np.zeros(num + 1, dtype=bool)
    isSeed[np.unique(labels[crMask])] = True
    if clean is not None:
        candidates = np.unique(labels[core])
        candidates = candidates[(candidates > 0) & ~isSeed[candidates]]
        boxes = ndimage.find_objects(labels)
        for ii in candidates:
            yy, xx = boxes[ii - 1]
            box = (slice(max(yy.start - 2, 0), yy.stop + 2), slice(max(xx.start - 2, 0), xx.stop + 2))
            region = labels[box] == ii
            near = ndimage.binary_dilation(region, structure=connectivity, iterations=2)
            peak = np.nanmax(image[box][region])
            isSaturated = region & saturated[box] if saturated is not None else None
            if isSaturated is not None and np.any(isSaturated):
                # A saturated pixel's true value is at least the saturation level, not what ISR interpolated
                level = coreThreshold
                if saturationLevel is not None:
                    values = np.broadcast_to(saturationLevel, image.shape)[box][isSaturated]
                    if np.any(np.isfinite(values)):
                        level = max(level, np.nanmin(values))
                peak = max(peak, level)
            background = np.nanmax(np.abs(clean[box][near]))
            isSeed[ii] = peak > minContrast*background
    isSeed[0] = False
    seeds = core & isSeed[labels]
    if not np.any(seeds):
        return seeds

    # Link through bright pixels
    labels, _ = ndimage.label(bright, structure=connectivity)
    ids = np.unique(labels[seeds])
    protons = np.isin(labels, ids[ids > 0]) | seeds

    # Bounded link into the faint wings
    for _ in range(maxLink):
        linked = ndimage.binary_dilation(protons, structure=connectivity) & significant
        if np.array_equal(linked, protons):
            break
        protons = linked

    # Grow only the pixels the CR finder missed: growing the whole region would
    # broaden the narrow, already-masked, parts of the tracks
    if nGrow > 0:
        missed = protons & ~crMask
        protons |= ndimage.binary_dilation(missed, structure=connectivity, iterations=nGrow)
    return protons


def binnedMedian(
    x: np.ndarray, y: np.ndarray, select: np.ndarray, perBin: int
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate the median in bins of ``x`` with equal numbers of points

    Parameters
    ----------
    x, y : `numpy.ndarray`
        Ordinate and abscissa.
    select : `numpy.ndarray` of `bool`
        Which points to use.
    perBin : `int`
        Number of points in each bin; the last bin also takes any leftover
        points.

    Returns
    -------
    xMedian, yMedian : `numpy.ndarray`
        Median of ``x`` and ``y`` in each bin. These are empty if fewer than
        ``perBin`` points are selected.
    """
    xx = x[select]
    yy = y[select]
    numBins = len(xx)//perBin
    if numBins == 0:
        return np.array([]), np.array([])
    indices = np.argsort(xx)
    xx = xx[indices]
    yy = yy[indices]
    num = (numBins - 1)*perBin  # The last bin is treated separately, as it includes any leftovers
    xMedian = np.append(np.median(xx[:num].reshape(numBins - 1, perBin), axis=1), np.median(xx[num:]))
    yMedian = np.append(np.median(yy[:num].reshape(numBins - 1, perBin), axis=1), np.median(yy[num:]))
    return xMedian, yMedian


class CosmicRayConnections(
    PipelineTaskConnections,
    dimensions=("instrument", "visit", "arm", "spectrograph"),
):
    inputExposures = InputConnection(
        name="postISRCCD",
        doc="Exposure to repair",
        storageClass="Exposure",
        dimensions=("instrument", "visit", "arm", "spectrograph"),
        multiple=True,
    )
    pfsConfig = PrerequisiteConnection(
        name="pfsConfig",
        doc="Top-end fiber configuration (of the first visit in the group)",
        storageClass="PfsConfig",
        dimensions=("instrument", "visit"),
    )
    fiberProfiles = PrerequisiteConnection(
        name="fiberProfiles",
        doc="Profile of fibers",
        storageClass="FiberProfileSet",
        dimensions=("instrument", "arm", "spectrograph"),
        isCalibration=True,
    )
    detectorMap = PrerequisiteConnection(
        name="detectorMap_calib",
        doc="Mapping from fiberId,wavelength to x,y",
        storageClass="DetectorMap",
        dimensions=("instrument", "arm", "spectrograph"),
        isCalibration=True,
    )

    masks = OutputConnection(
        name="crMask",
        doc="Cosmic ray mask",
        storageClass="Mask",
        dimensions=("instrument", "visit", "arm", "spectrograph"),
        multiple=True,
    )
    outputExposures = OutputConnection(
        name="calexp",
        doc="Exposure with cosmic rays masked",
        storageClass="Exposure",
        dimensions=("instrument", "visit", "arm", "spectrograph"),
        multiple=True,
    )

    def __init__(self, *, config=None):
        super().__init__(config=config)
        if not config:
            return
        if not self.config.doWriteExposure:
            self.outputs.remove("outputExposures")
        if not self.config.doCorrectSkyChange:
            for name in ("pfsConfig", "fiberProfiles", "detectorMap"):
                self.prerequisiteInputs.remove(name)

    def groupingAuto(self, instrument: str, visitList: Iterable[int], butler: Butler) -> dict[int, int]:
        """Adjust the quanta using the 'auto' grouping algorithm.

        We group visits by their pfsDesignId and visit0, which are stored in the
        pfsConfig.

        Parameters
        ----------
        instrument : `str`
            Name of the instrument.
        visitList : `iterable` of `int`
            List of visit numbers to group.
        butler : `lsst.daf.butler.Butler`
            Butler to use to retrieve data.

        Returns
        -------
        grouping : `dict` mapping `int` to `int`
            Mapping of visit to group numbers.
        """
        pfsConfigList = {
            visit: butler.get("pfsConfig", instrument=instrument, visit=visit) for visit in visitList
        }
        groupMapping = {
            visit: (
                pfsConfig.pfsDesignId,
                pfsConfig.visit0,
                butler.query_dimension_records("visit", instrument=instrument, visit=visit)[0].lamps
            ) for visit, pfsConfig in pfsConfigList.items()
        }
        groups = set(groupMapping.values())
        groupIds = dict(zip(groups, range(len(groups))))
        return {dataId: groupIds[gg] for dataId, gg in groupMapping.items()}

    def groupingSeparate(self, instrument: str, visitList: Iterable[int], butler: Butler) -> dict[int, int]:
        """Adjust the quanta using the separate grouping algorithm.

        Visits are assigned to separate groups.

        Parameters
        ----------
        instrument : `str`
            Name of the instrument.
        visitList : `iterable` of `int`
            List of visit numbers to group.
        butler : `lsst.daf.butler.Butler`
            Butler to use to retrieve data (unused).

        Returns
        -------
        grouping : `dict` mapping `int` to `int`
            Mapping of visit to group numbers.
        """
        return dict(zip(visitList, itertools.count()))

    def groupingAll(self, instrument: str, visitList: Iterable[int], butler: Butler) -> dict[int, int]:
        """Adjust the quanta using the all grouping algorithm.

        All visits are assigned to the same group.

        Parameters
        ----------
        instrument : `str`
            Name of the instrument.
        visitList : `iterable` of `int`
            List of visit numbers to group.
        butler : `lsst.daf.butler.Butler`
            Butler to use to retrieve data (unused).

        Returns
        -------
        grouping : `dict` mapping `int` to `int`
            Mapping of visit to group numbers.
        """
        return {visit: 0 for visit in visitList}

    def groupingManual(self, instrument: str, visitList: Iterable[int], butler: Butler) -> dict[int, int]:
        """Adjust the quanta using the manual grouping algorithm.

        Visits are assigned to groups according to the ``groups`` configuration
        parameter.

        Parameters
        ----------
        instrument : `str`
            Name of the instrument.
        visitList : `iterable` of `int`
            List of visit numbers to group.
        butler : `lsst.daf.butler.Butler`
            Butler to use to retrieve data (unused).

        Returns
        -------
        grouping : `dict` mapping `int` to `int`
            Mapping of visit to group numbers.
        """
        groups = self.config.groups
        return {visit: groups[visit] for visit in visitList}

    def adjust_all_quanta(self, adjuster: QuantaAdjuster) -> None:
        """Customize the set of quanta predicted for this task during quantum
        graph generation.

        Parameters
        ----------
        adjuster : `QuantaAdjuster`
            A helper object that implementations can use to modify the
            under-construction quantum graph.

        Notes
        -----
        This hook is called before `adjustQuantum`, which is where built-in
        checks for `NoWorkFound` cases and missing prerequisites are handled.
        This means that the set of preliminary quanta seen by this method could
        include some that would normally be dropped later.
        """
        dataIdList = list(adjuster.iter_data_ids())
        if len(dataIdList) == 0:
            return

        instrument = set(dataId["instrument"] for dataId in dataIdList)
        if len(instrument) != 1:
            raise RuntimeError("Cannot group data from different instruments")
        instrument = instrument.pop()

        # Get the groups
        menu = dict(
            auto=self.groupingAuto,
            separate=self.groupingSeparate,
            all=self.groupingAll,
            manual=self.groupingManual,
        )
        method = menu[self.config.grouping]
        visitList = set(dataId["visit"] for dataId in dataIdList)
        grouping: Mapping[int, int] = method(instrument, visitList, adjuster.butler)  # visit -> group
        groups: set[int] = set(grouping.values())

        # Sort the dataId list by arm+spectrograph
        camera: dict[(str, int), list[DataCoordinate]] = defaultdict(list)
        for dataId in dataIdList:
            name = (dataId["arm"], dataId["spectrograph"])
            camera[name].append(dataId)

        # Divide each list of dataIds into groups
        for dataIdList in camera.values():
            target: dict[int, list[DataCoordinate]] = {gg: [] for gg in groups}  # group -> list of dataIds
            for dataId in dataIdList:
                visit = dataId["visit"]
                target[grouping[visit]].append(dataId)
            for coordList in target.values():
                if len(coordList) <= 1:
                    continue
                coordList.sort()
                first = coordList[0]
                for other in coordList[1:]:
                    adjuster.add_input(first, "inputExposures", other)
                    if self.config.doWriteExposure:
                        adjuster.move_output(first, "outputExposures", other)
                    adjuster.move_output(first, "masks", other)
                    adjuster.remove_quantum(other)


class CosmicRayConfig(PipelineTaskConfig, pipelineConnections=CosmicRayConnections):
    """Configuration for CosmicRayTask"""
    minVisitsMedian = Field(dtype=int, default=5, doc="Minimum number of visits to use median")
    modelPsf = GaussianPsfFactory.makeField(doc="Model PSF")
    cosmicray = ConfigField(dtype=FindCosmicRaysConfig, doc="Find cosmic rays")
    grow = Field(dtype=int, default=3, doc="Radius to grow CRs")
    doCosmicRay = Field(dtype=bool, default=True, doc="Remove cosmic rays?")
    doH4MorphologicalCRs = Field(dtype=bool, default=True, doc="""Use morphological CR rejection for H4RGs?
    The up-the-ramp code in ISR tests each pixel on its own, along the ramp, so it cannot use a CR's
    spatial footprint; this pass supplies that.""")
    repair = ConfigurableField(target=PfsRepairTask, doc="Task to repair artifacts; used for single exposure")
    grouping = ChoiceField(
        dtype=str,
        default="auto",
        allowed=dict(
            auto="Select groupings automatically, using pfsConfig",
            separate="Visits are in separate groups",
            all="Use all visits in a group",
            manual="Specify the grouping manually",
        ),
        doc="Algorithm to use for grouping visits",
    )
    groups = DictField(
        keytype=int,
        itemtype=int,
        default={},
        doc=(
            "Manual specification of visit groups; only used if grouping=manual. "
            "Keys are the visit numbers, and the values are the group numbers (which may be arbitrary)."
        ),
    )
    doWriteExposure = Field(dtype=bool, default=False, doc="Write CR-masked exposure?")
    scaleFluxMinSnr = Field(dtype=float, default=2.0,
                            doc="Minimum S/N threshold for pixels used to compute per-image flux scales.")
    scaleFluxMinExcessFactor = Field(dtype=float, default=3.0,
                                     doc=("Required excess, over the Gaussian-noise expectation "
                                          "of pixels consistently above `scaleFluxMinSnr` "
                                          "in all images for flux scaling to be trusted."))
    scaleFluxMinNPixels = Field(dtype=int, default=500,
                                doc="Minimum number of pixels passing the S/N cuts")
    doNormalizeChiRms = Field(dtype=bool, default=True,
                              doc=("Normalize chi to have RMS = 1.0 (workaround for imperfect noise model; "
                                   "disable once better characterized)."))
    doSlowProtons = Field(dtype=bool, default=True,
                          doc=("Mask slow protons: very bright, PSF-wide events whose narrow ends are "
                               "identified as CRs? Only applied to CCDs, not H4RGs"))
    slowProtonCoreThreshold = Field(dtype=float, default=20000.0,
                                    doc="Minimum difference-image value (electrons) in a slow proton's core")
    slowProtonLinkThreshold = Field(dtype=float, default=2000.0,
                                    doc="Minimum difference-image value (electrons) to link to a slow proton")
    slowProtonNSigma = Field(dtype=float, default=5.0,
                             doc="Significance threshold for the wings of a slow proton")
    slowProtonMaxLink = Field(dtype=int, default=3,
                              doc="Maximum number of pixels to link into the wings of a slow proton")
    slowProtonGrow = Field(dtype=int, default=1,
                           doc="Number of pixels to grow the parts of slow protons not already masked as CRs")
    slowProtonMinContrast = Field(dtype=float, default=10.0,
                                  doc=("Minimum ratio of the peak of a slow proton not touching a CR to "
                                       "the nearby absolute value of the clean image"))
    doCorrectSkyChange = Field(dtype=bool, default=False,
                               doc=("Correct the difference images for changes in the sky spectrum between "
                                    "the exposures before the final search for CRs? Only applied to CCD "
                                    "exposures with no (non-engineering) lamps on"))
    selectSky = ConfigurableField(target=SelectFibersTask, doc="Select fibers used to measure the sky change")
    selectApply = ConfigurableField(target=SelectFibersTask,
                                    doc=("Select fibers that see the sky, and to which the sky-change "
                                         "correction is applied"))
    skyChangeMinFibers = Field(dtype=int, default=10,
                               doc="Minimum number of sky fibers required to correct for the sky change")
    skyChangeBinFraction = Field(dtype=float, default=0.5,
                                 doc=("Number of points in each wavelength bin of the sky-change model, as "
                                      "a fraction of the number of sky fibers"))
    skyChangeRejection = Field(dtype=float, default=5.0,
                               doc=("Rejection threshold (robust standard deviations) for sky fibers with "
                                    "discrepant chi^2 relative to the sky-change model"))
    skyChangeCommonCrFraction = Field(dtype=float, default=0.3,
                                      doc=("Minimum fraction of sky fibers identified as CRs at the same "
                                           "wavelength for those identifications to be considered "
                                           "residuals of the sky change rather than CRs"))
    skyChangeIterations = RangeField(dtype=int, default=4, min=0, doc="Number of fiber-rejection iterations")
    skyChangeMask = ListField(dtype=str, default=["NO_DATA", "BAD", "SAT", "CR"],
                              doc="Mask planes to ignore when measuring the sky change")

    def setDefaults(self):
        super().setDefaults()
        self.selectSky.targetType = ["SKY"]
        self.selectApply.targetType = ["SCIENCE", "SKY", "FLUXSTD"]
        self.repair.interp.modelPsf.defaultFwhm = 1.5  # FWHM of the PSF in pixels, for single exposure
        self.modelPsf.defaultFwhm = 4.0  # Not the real PSF FWHM, but this sets the CR finding sensitivity
        self.cosmicray.nCrPixelMax = 100000000


class CosmicRayTask(PipelineTask):
    """Perform cosmic-ray removal

    Exposures are grouped (see ``config.grouping``). For a group of two or more
    exposures, we construct a clean image from the flux-scaled exposures and
    find CRs in the difference between each exposure and the clean image;
    on CCDs, we also mask slow protons (`findSlowProtons`), and optionally
    correct the difference images for changes in the sky spectrum
    (``config.doCorrectSkyChange``). A single exposure is processed with the
    standard single-exposure cosmic-ray removal (``config.repair``).
    """
    ConfigClass: ClassVar[Type[Config]] = CosmicRayConfig
    config: CosmicRayConfig

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.makeSubtask("repair")
        self.makeSubtask("selectSky")
        self.makeSubtask("selectApply")

    def runQuantum(
            self,
            butler: QuantumContext,
            inputRefs: InputQuantizedConnection,
            outputRefs: OutputQuantizedConnection
    ) -> None:
        """Entry point for running the task under the Gen3 middleware"""
        exposures = butler.get(inputRefs.inputExposures)
        kwargs = {}
        if self.config.doCorrectSkyChange:
            kwargs = dict(
                pfsConfig=butler.get(inputRefs.pfsConfig),
                fiberProfiles=butler.get(inputRefs.fiberProfiles),
                detectorMap=butler.get(inputRefs.detectorMap),
            )
        outputs = self.run(exposures, **kwargs)
        butler.put(outputs.masks, outputRefs.masks)
        if self.config.doWriteExposure:
            butler.put(outputs.exposures, outputRefs.outputExposures)

    def run(
        self,
        exposures: List["Exposure"],
        pfsConfig: "PfsConfig" | None = None,
        fiberProfiles: "FiberProfileSet" | None = None,
        detectorMap: "DetectorMap" | None = None,
    ) -> Struct:
        """Perform cosmic-ray removal

        If ``doCorrectSkyChange`` is set (and the other inputs are provided),
        we first find CRs in the plain difference images, then use those masks
        to measure the change in the sky spectrum between each exposure and
        the mean of all of them (see `correctSkyChange`), subtract it, and
        find CRs again in the corrected difference images. This prevents
        residuals of sky lines that vary independently (e.g., OH and O2) from
        being identified as CRs or slow protons.

        Parameters
        ----------
        exposures : `list` of `lsst.afw.image.Exposure`
            Exposures to repair.
        pfsConfig : `pfs.datamodel.PfsConfig`, optional
            Top-end fiber configuration; required to correct for the sky
            change.
        fiberProfiles : `pfs.drp.stella.FiberProfileSet`, optional
            Profiles of the fibers; required to correct for the sky change.
        detectorMap : `pfs.drp.stella.DetectorMap`, optional
            Mapping from fiberId,wavelength to x,y; required to correct for
            the sky change.

        Returns
        -------
        result : `lsst.pipe.base.Struct`
            Results of cosmic-ray removal.
        """
        result = Struct(exposures=exposures, masks=[exp.mask for exp in exposures])
        if len(exposures) == 0:
            return result
        if not self.config.doCosmicRay:
            return result
        if exposures[0].getDetector().getName().startswith("n") and not self.config.doH4MorphologicalCRs:
            self.log.info("Morphological CR rejection is disabled for H4RGs")
            return result

        # Single exposure cosmic-ray removal: use the repair task
        if len(exposures) == 1:
            self.log.warning("No subtraction possible with single exposure; using sub-optimal CR removal")
            for exp in exposures:
                self.runSingle(exp)
            return result

        # Multiple exposure cosmic-ray removal
        clean = self.calculateCleanImage([exposure.getMaskedImage() for exposure in exposures])
        result.mergeItems(clean, "image", "scales")
        psf = self.config.modelPsf.apply()
        # default rms to 1.0 if doNormalizeChiRms is disabled.
        rms = self.calculateChiRms(exposures, clean) if self.config.doNormalizeChiRms else 1.0
        isCcd = not exposures[0].getDetector().getName().startswith("n")
        doSlowProtons = self.config.doSlowProtons and isCcd
        satBit = exposures[0].mask.getPlaneBitMask("SAT")
        saturatedAll = np.logical_and.reduce([(exp.mask.array & satBit) != 0 for exp in exposures])
        saturationLevel = self.getSaturationLevel(exposures[0]) if doSlowProtons else None
        for exp, scale in zip(exposures, clean.scales):
            self.findCosmicRays(
                exp.getMaskedImage(),
                psf,
                clean.image,
                scale,
                rms,
                doSlowProtons,
                saturatedAll,
                saturationLevel,
            )

        if self.config.doCorrectSkyChange and isCcd:
            corrected = self.correctSkyChange(exposures, clean.scales, pfsConfig, fiberProfiles, detectorMap)
            if corrected is not None:
                # The correction is relative to the original flux scales, so we must keep them
                clean = self.calculateCleanImage(corrected, clean.scales)
                result.image = clean.image
                result.scales = clean.scales
                if self.config.doNormalizeChiRms:
                    rms = self.calculateChiRms([ExposureF(image) for image in corrected], clean)
                for image, scale in zip(corrected, clean.scales):
                    self.findCosmicRays(
                        image, psf, clean.image, scale, rms, doSlowProtons, saturatedAll, saturationLevel
                    )

        self.findOverlaps([exp.mask for exp in exposures])

        return result

    def correctSkyChange(
        self,
        exposures: List["Exposure"],
        scales: np.ndarray,
        pfsConfig: "PfsConfig" | None,
        fiberProfiles: "FiberProfileSet" | None,
        detectorMap: "DetectorMap" | None,
    ) -> List[MaskedImageF] | None:
        """Correct the exposures for changes in the sky spectrum

        The clean image is built on the assumption that the exposures differ
        only by a scale factor, but the components of the sky spectrum (e.g.,
        OH and O2) vary independently, leaving residuals of bright sky lines
        in the difference images. We measure the change for each exposure
        from the sky fibers and subtract it.

        The reference image is the mean of the scaled exposures (the minimum
        used for the clean image when there are few exposures is biased).
        For each exposure, we extract the sky fibers from the difference
        between the exposure and the scaled reference, fit a 1-D sky-change
        spectrum (the median in bins of wavelength, rejecting discrepant
        fibers), and subtract it from the fibers that see the sky (those
        selected by ``selectApply``; e.g., not fibers behind black dots),
        rendered in 2-D using the fiber profiles. Pixels identified as CRs in any exposure are excluded
        from the fit, unless they are common to many fibers at the same
        wavelength (in which case they are residuals of the sky change).

        Parameters
        ----------
        exposures : `list` of `lsst.afw.image.Exposure`
            Exposures, with CRs flagged in the mask.
        scales : `numpy.ndarray`
            Flux scale factors for each exposure.
        pfsConfig : `pfs.datamodel.PfsConfig` or `None`
            Top-end fiber configuration.
        fiberProfiles : `pfs.drp.stella.FiberProfileSet` or `None`
            Profiles of the fibers.
        detectorMap : `pfs.drp.stella.DetectorMap` or `None`
            Mapping from fiberId,wavelength to x,y.

        Returns
        -------
        corrected : `list` of `lsst.afw.image.MaskedImageF`, or `None`
            Corrected images, sharing the mask (but not the image or variance)
            of the corresponding exposure; or `None` if no correction is
            possible.
        """
        if pfsConfig is None or fiberProfiles is None or detectorMap is None:
            self.log.warning(
                "Not correcting for sky change: pfsConfig, fiberProfiles and detectorMap are required"
            )
            return None
        lamps = set().union(*[getLamps(exp.getMetadata()) for exp in exposures])
        lamps = {ll for ll in lamps if not ll.endswith("_eng")}
        if lamps:
            self.log.info("Not correcting for sky change: lamps %s are on", sorted(lamps))
            return None

        # Fibers that see the sky (and so need correcting), and the subset that see only the sky
        fiberId = sorted(set(detectorMap.fiberId) & set(fiberProfiles.fiberId) & set(pfsConfig.fiberId))
        pfsConfig = pfsConfig.select(fiberId=fiberId)
        applyFiberId = set(self.selectApply.run(pfsConfig).fiberId)
        skyFiberId = set(self.selectSky.run(pfsConfig).fiberId) & applyFiberId
        if len(skyFiberId) < self.config.skyChangeMinFibers:
            self.log.info("Not correcting for sky change: only %d sky fibers", len(skyFiberId))
            return None

        fiberTraces = FiberTraceSet(len(applyFiberId))
        skyTraces = FiberTraceSet(len(skyFiberId))
        for ff in sorted(applyFiberId):
            try:
                trace = fiberProfiles[ff].makeFiberTraceFromDetectorMap(detectorMap, ff)
            except RuntimeError as exc:
                self.log.debug("Unable to make trace for fiberId=%d: %s", ff, exc)
                continue  # Probably off the image
            fiberTraces.add(trace)
            if ff in skyFiberId:
                skyTraces.add(trace)
        if len(skyTraces) < self.config.skyChangeMinFibers:
            self.log.info("Not correcting for sky change: only %d sky fiber traces", len(skyTraces))
            return None

        # Reference: mean of the scaled exposures. A CR in any exposure affects the difference images of
        # all of them, so we flag it in all of them.
        images = [exp.getMaskedImage() for exp in exposures]
        crBit = images[0].mask.getPlaneBitMask("CR")
        reference = np.zeros_like(images[0].image.array)
        isCR = np.zeros(reference.shape, dtype=bool)
        for mi, ss in zip(images, scales):
            reference += mi.image.array/ss
            isCR |= (mi.mask.array & crBit) != 0
        reference /= len(images)

        corrected = []
        for mi, ss in zip(images, scales):
            diff = MaskedImageF(mi.image.clone(), mi.mask.clone(), mi.variance)
            diff.image.array -= reference*ss
            diff.mask.array[isCR] |= crBit
            model = self.fitSkyChange(diff, skyTraces, fiberTraces, detectorMap)
            if model is None:
                return None
            image = MaskedImageF(mi.image.clone(), mi.mask, mi.variance.clone())
            image.image.array -= model.array
            corrected.append(image)
        return corrected

    def fitSkyChange(
        self,
        diff: MaskedImageF,
        skyTraces: FiberTraceSet,
        fiberTraces: FiberTraceSet,
        detectorMap: "DetectorMap",
    ) -> "Image | None":
        """Fit the sky change in a difference image

        Parameters
        ----------
        diff : `lsst.afw.image.MaskedImageF`
            Difference between an exposure and the (scaled) reference image.
        skyTraces : `pfs.drp.stella.FiberTraceSet`
            Fiber traces for the sky fibers.
        fiberTraces : `pfs.drp.stella.FiberTraceSet`
            Fiber traces for all fibers.
        detectorMap : `pfs.drp.stella.DetectorMap`
            Mapping from fiberId,wavelength to x,y.

        Returns
        -------
        model : `lsst.afw.image.Image`
            Model of the sky change in the difference image, or `None` if there
            are too few good sky pixels to fit it.
        """
        badBitMask = diff.mask.getPlaneBitMask(self.config.skyChangeMask)
        crBitMask = diff.mask.getPlaneBitMask("CR") & badBitMask
        # CR pixels are included in the extraction, and we decide afterwards whether to reject them
        spectra = skyTraces.extractSpectra(diff, badBitMask & ~crBitMask)
        wavelength = np.array([detectorMap.getWavelength(ff) for ff in spectra.getAllFiberIds()])
        norm = spectra.getAllNormalizations()
        with np.errstate(divide="ignore", invalid="ignore"):
            flux = spectra.getAllFluxes()/norm
            error = np.sqrt(spectra.getAllVariances())/norm
        masks = spectra.getAllMasks()
        good = (masks & (badBitMask & ~crBitMask)) == 0
        good &= np.isfinite(flux) & np.isfinite(error) & (norm > 0)

        # Residuals of the changing sky are themselves identified as CRs by the first pass, and we need to
        # include them in the fit. Unlike real CRs, they appear at the same wavelength in many fibers.
        numFibers = len(spectra)
        isCR = (masks & crBitMask) != 0
        indices = np.argsort(wavelength, axis=None)
        crFraction = np.empty(isCR.size, dtype=float)
        crFraction[indices] = ndimage.uniform_filter1d(
            isCR.flatten()[indices].astype(float), numFibers, mode="nearest"
        )
        isCommon = crFraction.reshape(isCR.shape) > self.config.skyChangeCommonCrFraction
        good &= ~isCR | isCommon

        perBin = max(int(self.config.skyChangeBinFraction*numFibers), 5)
        rejected = np.zeros(numFibers, dtype=bool)
        for iteration in range(self.config.skyChangeIterations + 1):
            binWavelength, binFlux = binnedMedian(wavelength, flux, good & ~rejected[:, None], perBin)
            if len(binWavelength) == 0:
                self.log.warning("Not correcting for sky change: too few good sky pixels")
                return None
            if iteration == self.config.skyChangeIterations:
                break  # Final fit, after the last rejection
            model = np.interp(wavelength, binWavelength, binFlux)
            with np.errstate(divide="ignore", invalid="ignore"):
                chi2 = np.where(good, np.clip((flux - model)/error, -50, 50)**2, 0.0)
                chiRms = np.sqrt(chi2.sum(axis=1)/good.sum(axis=1))
            use = ~rejected & np.isfinite(chiRms)
            if not np.any(use):
                break
            median = np.median(chiRms[use])
            spread = max(1.4826*np.median(np.abs(chiRms[use] - median)), 1.0e-3)
            reject = use & (chiRms > median + self.config.skyChangeRejection*spread)
            if not np.any(reject):
                break
            rejected |= reject
        self.log.debug("Sky change: rejected %d of %d sky fibers", rejected.sum(), numFibers)

        # Render for all fibers; the spectrum normalisation is the sum of the trace in each row
        height = diff.getHeight()
        model = SpectrumSet(len(fiberTraces), height)
        for spectrum, ft in zip(model, fiberTraces):
            spectrum.fiberId = ft.fiberId
            box = ft.trace.getBBox()
            norm = np.zeros(height)
            norm[box.getMinY():box.getMaxY() + 1] = ft.trace.image.array.sum(axis=1)
            spectrum.flux[:] = np.interp(detectorMap.getWavelength(ft.fiberId), binWavelength, binFlux)*norm
        return model.makeImage(diff.getBBox(), fiberTraces)

    def runSingle(self, exposure: "Exposure") -> None:
        """Perform cosmic-ray removal on a single exposure"""
        modelPsfConfig = self.config.repair.interp.modelPsf
        psf = modelPsfConfig.apply()
        exposure.setPsf(psf)
        self.repair.run(exposure)
        return exposure

    def computeFluxScale(self, stack, snrStack, minSnr, minExcessFactor, minNPixels):
        """Compute per-image multiplicative flux scales from a stack.

        Pixels used to determine the scaling are selected using a per-pixel
        S/N map. For each pixel, we require that it is above `minSnr` in
        all images, which rejects pixels contaminated in only one image
        (e.g. cosmic rays).

        The fraction of such high-S/N pixels is compared to the fraction
        expected from a standard normal distribution in S/N units (using
        `minSnr` and the number of images). This uses a Gaussian tail as
        an approximate noise model for S/N.
        If the observed fraction does not exceed this
        expectation by at least `minExcessFactor`, or if the absolute
        number of selected pixels is less than `minNPixels`, the scaling
        is considered unreliable and a RuntimeError is raised.

        Parameters
        ----------
        stack : `numpy.ndarray` or `numpy.ma.MaskedArray`
            Image cube with shape (nImages, ny, nx) containing the input
            images.
        snrStack : `numpy.ndarray` or `numpy.ma.MaskedArray`
            Image cube with shape (nImages, ny, nx) containing the per-image
            S/N maps (image / sqrt(variance)), with masking consistent
            with `stack`.
        minSnr : `float`
            Minimum S/N threshold in a single image. A pixel must exceed
            this threshold in all images to be used for flux scaling.
        minExcessFactor : `float`
            Factor by which the observed fraction of consistently
            high-S/N pixels must exceed the expectation from pure
            Gaussian noise for flux scaling to be considered reliable.
        minNPixels : `int`
            Minimum number of pixels passing the S/N consistency cuts
            required to compute the flux scales.

        Returns
        -------
        fluxes : `numpy.ndarray`
            Array of length nImages containing the multiplicative flux
            scales, normalised so that their mean is 1.

        Raises
        ------
        RuntimeError
            Raised if the number of selected pixels is too small or if
            their fraction is not significantly above the Gaussian-noise
            expectation.
        """

        def gaussianTailProb(minSnr: float, nImages: int = 1) -> float:
            """One-sided tail probability that a pixel exceeds minSnr in all images.

            Assumes each image has independent standard normal noise Z ~ N(0, 1).
            For one image this returns P(Z > minSnr); for multiple images it
            returns P(Z_1 > minSnr, ..., Z_n > minSnr) = P(Z > minSnr)**nImages.
            """
            pSingle = 0.5 * math.erfc(minSnr / math.sqrt(2.0))
            return pSingle ** nImages

        num, nRows, nCols = stack.shape
        # Build a reference image; the median of ratios is used for the scale.
        refImage = np.nanmean(stack, axis=0)
        # Computing a mask where pixels are consistently above minSNR.
        maskSNR = np.isfinite(refImage) & np.isfinite(snrStack) & (snrStack > minSnr)
        maskSNR = maskSNR.sum(axis=0) == num
        # Calculating absolute number and fraction to be compared with a gaussian distribution.
        nPixels = maskSNR.sum()
        fracPixels = nPixels / (nRows * nCols)

        if fracPixels < minExcessFactor * gaussianTailProb(minSnr, num) or nPixels < minNPixels:
            raise RuntimeError("No valid high-flux pixels found to compute flux scales")

        fluxes = np.empty(num, dtype=float)
        for ii in range(num):
            ratios = stack[ii][maskSNR] / refImage[maskSNR]
            fluxes[ii] = np.nanmedian(ratios)

        fluxes /= np.nanmean(fluxes)

        return fluxes

    def calculateCleanImage(
        self, images: List["MaskedImage"], scales: np.ndarray | None = None
    ) -> MaskedImageF:
        """Calculate a cleaned image from a list of images

        Parameters
        ----------
        images : `list` of `lsst.afw.image.MaskedImage`
            List of images to clean.
        scales : `numpy.ndarray`, optional
            Flux scales for the images; if not provided, they are measured.

        Returns
        -------
        image : `lsst.afw.image.MaskedImageF`
            Cleaned image.
        scales : `numpy.ndarray`
            Scaling factor to multiply the cleaned image by to match the
            input image.
        """
        num = len(images)
        dims = images[0].getDimensions()
        for image in images:
            if image.getDimensions() != dims:
                raise ValueError("Images must have the same dimensions")

        stack = np.empty((num, dims.getY(), dims.getX()), dtype=np.float32)
        varStack = np.empty((num, dims.getY(), dims.getX()), dtype=np.float32)
        maskStack = np.empty((num, dims.getY(), dims.getX()), dtype=np.int32)

        for ii, image in enumerate(images):
            stack[ii] = image.image.array.copy()
            varStack[ii] = image.variance.array.copy()
            maskStack[ii] = image.mask.array != 0

        if scales is not None:
            fluxes = np.array(scales, dtype=float)
        else:
            # build S/N cube safely: do not take sqrt of non-positive or non-finite variance
            varSafe = np.where(np.isfinite(varStack) & (varStack > 0), varStack, np.nan)
            with np.errstate(divide="ignore", invalid="ignore"):
                snrStack = stack / np.sqrt(varSafe)

            snrMask = maskStack | ~np.isfinite(varSafe)

            try:
                fluxes = self.computeFluxScale(
                    np.ma.array(stack, mask=maskStack),
                    np.ma.array(snrStack, mask=snrMask),
                    self.config.scaleFluxMinSnr,
                    self.config.scaleFluxMinExcessFactor,
                    self.config.scaleFluxMinNPixels
                )
            except RuntimeError:
                self.log.warning("Could not calculate per-image scaling falling back to unity...")
                fluxes = np.ones(num)

        # Apply the scales to put all images on a common flux scale
        stack /= fluxes[:, None, None]
        varStack /= fluxes[:, None, None] ** 2

        # set clean image array.
        operation = np.nanmin if num < self.config.minVisitsMedian else np.nanmedian

        clean = MaskedImageF(dims)
        clean.image.array[:] = operation(stack, axis=0)
        # set clean image mask.
        clean.mask.array[:] = 0
        clean.mask.array[~np.isfinite(clean.image.array)] = images[0].mask.getPlaneBitMask("BAD")
        # set clean image variance.
        clean.variance.array[:] = self.calculateCleanImageVariance(stack, varStack)

        return Struct(image=clean, scales=fluxes)

    def calculateCleanImageVariance(self, stack, varStack):
        """Propagate variance for the cleaned image.

        Parameters
        ----------
        stack : `numpy.ndarray`
            Rescaled image cube with shape (nImages, nRows, nCols).
        varStack : `numpy.ndarray`
            Rescaled variance cube with shape (nImages, nRows, nCols),
            already divided by the square of the flux scales.

        Returns
        -------
        cleanVariance : `numpy.ndarray`
            Per-pixel variance for the cleaned image.
        """
        num, nRows, nCols = stack.shape
        cleanVariance = np.full((nRows, nCols), np.nan, dtype=np.float32)

        if num < self.config.minVisitsMedian:
            # variance of the pixel that contributed the minimum value
            safeStack = np.where(np.isfinite(stack), stack, np.inf)
            idxMin = np.argmin(safeStack, axis=0)
            rows, cols = np.indices((nRows, nCols))
            cleanVariance = varStack[idxMin, rows, cols]
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                invVar = np.where(varStack > 0, 1.0 / varStack, 0.0)
            sumInvVar = np.sum(invVar, axis=0)

            positive = sumInvVar > 0
            cleanVariance[positive] = 1.0 / sumInvVar[positive]
            cleanVariance[positive] *= np.pi / 2

        return cleanVariance

    def calculateChiRms(self, images: List["Exposure"], clean) -> float:
        """Estimate the RMS of the chi distribution between scaled exposures.

        This computes an empirical chi field using the difference of two
        scaled exposures and the summed variance from two (possibly other)
        scaled exposures. Using variance from different exposures reduces
        correlations between the noise in the numerator and denominator
        when more than two images are available.

        For a list of images ``images``:

        - the first two entries (indices 0 and 1) provide the images for
          the numerator;
        - the last two entries (indices -2 and -1) provide the variance for
          the denominator (after rescaling).

        With exactly 2 images, the same pair is used for both numerator
        and denominator; with 3 images, the middle one is used in both.
        The method works for any number of images >= 2, but behaves best
        when at least 4 independent exposures are available.

        The chi image is

            chi = (I1/scale[0] - I2/scale[1]) / sqrt(V3/scale[-2]**2 + V4/scale[-1]**2),

        and the returned value is a robust RMS of this chi distribution,
        computed with ``robustRms`` (ignoring NaNs). In the ideal case
        (perfect model and correctly estimated variances), this RMS should
        be close to 1.

        Parameters
        ----------
        images : `list` of `lsst.afw.image.Exposure`
            Input exposures used to estimate the chi RMS. The first two
            entries provide the images for the numerator; the last two
            entries provide the variance for the denominator (after
            rescaling). A minimum of 2 images is required.
        clean : `lsst.pipe.base.Struct`
            Result of `calculateCleanImage`, expected to have a `scales`
            attribute containing the per-image flux scales.

        Returns
        -------
        rms : `float`
            Robust RMS of the chi distribution, in units where an ideal
            model would give chi ~ N(0, 1).
        """
        exp1 = images[0].getMaskedImage()
        exp2 = images[1].getMaskedImage()
        exp3 = images[-2].getMaskedImage()
        exp4 = images[-1].getMaskedImage()

        I1 = exp1.image.array / clean.scales[0]
        I2 = exp2.image.array / clean.scales[1]

        V3 = exp3.variance.array / (clean.scales[-2]) ** 2
        V4 = exp4.variance.array / (clean.scales[-1]) ** 2

        varSum = V3 + V4
        # mark non-positive or non-finite variance as NaN so sqrt does not warn
        varSafe = np.where(np.isfinite(varSum) & (varSum > 0), varSum, np.nan)

        with np.errstate(invalid="ignore", divide="ignore"):
            chi = (I1 - I2) / np.sqrt(varSafe)

        rms = robustRms(chi, nanSafe=True)

        return rms

    # see below (median case)
    def getSaturationLevel(self, exposure: "Exposure") -> np.ndarray:
        """Return the saturation level of each pixel, in electrons

        ISR (``PfsAssembleCcdTask``) converts the image to electrons and
        resets the gains in the detector to unity, recording the original
        gains in the header (``PFS AMP<name> GAIN ORIG``). The amplifier
        saturation levels are in raw ADU, including the bias, so the result
        slightly overestimates the true saturation level.

        Parameters
        ----------
        exposure : `lsst.afw.image.Exposure`
            Exposure after ISR.

        Returns
        -------
        level : `numpy.ndarray`
            Saturation level of each pixel, in electrons; NaN where unknown.
        """
        level = np.full(exposure.image.array.shape, np.nan, dtype=float)
        detector = exposure.getDetector()
        if detector is None:
            return level
        metadata = exposure.getMetadata()
        x0, y0 = exposure.getXY0()
        for amp in detector:
            saturation = amp.getSaturation()
            if not np.isfinite(saturation):
                continue
            key = f"PFS AMP{amp.getName()} GAIN ORIG"
            gain = metadata.getScalar(key) if metadata.exists(key) else amp.getGain()
            box = amp.getBBox()
            level[box.getMinY() - y0:box.getMaxY() + 1 - y0, box.getMinX() - x0:box.getMaxX() + 1 - x0] = (
                saturation*gain
            )
        return level

    def findCosmicRays(
        self,
        image: "MaskedImage",
        psf: "Psf",
        clean: MaskedImageF,
        scale: float,
        rms: float,
        doSlowProtons: bool = False,
        saturatedAll: np.ndarray | None = None,
        saturationLevel: np.ndarray | None = None,
    ):
        """Find cosmic rays in an image.

        We subtract the clean image and then find cosmic rays in the residual.

        Parameters
        ----------
        image : `lsst.afw.image.MaskedImage`
            Image to find cosmic rays in.
        psf : `lsst.afw.detection.Psf`
            PSF model.
        clean : `lsst.afw.image.MaskedImageF`
            Cleaned image.
        scale : `float`
            Scaling factor to multiply the cleaned image by to match the
            input image.
        rms : `float`
            Scaling factor used to renormalise the variance so that the
            residuals are approximately chi-distributed with N(0, 1).
        doSlowProtons : `bool`, optional
            Also mask slow protons (see `findSlowProtons`)?
        saturatedAll : `numpy.ndarray` of `bool`, optional
            Pixels that are saturated in all the exposures. Pixels saturated
            in this image but not in all the exposures are candidate slow
            protons.
        saturationLevel : `numpy.ndarray`, optional
            Saturation level of each pixel, in electrons (see
            `getSaturationLevel`).
        """
        subtracted = MaskedImageF(image.image.clone(), image.mask, image.variance.clone())
        subtracted.image.array -= clean.image.array * scale
        subtracted.variance.array += clean.variance.array * scale ** 2
        subtracted.variance.array *= rms ** 2

        crBit = image.mask.getPlaneBitMask("CR")
        image.mask &= ~crBit
        cosmicrays = findCosmicRays(subtracted, psf, 0.0, makePropertySet(self.config.cosmicray), True)

        num = 0
        numPixels = 0
        if cosmicrays is not None:
            setMaskFromFootprintList(image.mask, cosmicrays, crBit)
            num = len(cosmicrays)
            numPixels = np.sum((image.mask.array & crBit) != 0)

        self.log.info("Found %d cosmic rays (%d pixels)", num, numPixels)

        if doSlowProtons:
            isCR = (image.mask.array & crBit) != 0
            saturated = (image.mask.array & image.mask.getPlaneBitMask("SAT")) != 0
            if saturatedAll is not None:
                saturated &= ~saturatedAll
            protons = findSlowProtons(
                subtracted.image.array,
                subtracted.variance.array,
                isCR,
                self.config.slowProtonCoreThreshold,
                self.config.slowProtonLinkThreshold,
                self.config.slowProtonNSigma,
                self.config.slowProtonMaxLink,
                self.config.slowProtonGrow,
                clean=clean.image.array*scale,
                minContrast=self.config.slowProtonMinContrast,
                saturated=saturated,
                saturationLevel=saturationLevel,
            )
            image.mask.array[protons] |= crBit
            self.log.info("Masked %d additional pixels from slow protons", np.sum(protons & ~isCR))

    def findOverlaps(self, masks: List["Mask"]):
        """Find overlapping cosmic rays in a set of masks

        The cleaned image will still include cosmic rays if they are present in
        all the input images. To remove these, we find the pixels that are
        near identified cosmic rays in all images.

        Parameters
        ----------
        masks : `list` of `lsst.afw.image.Mask`
            Masks to find overlapping cosmic rays in.
        """
        num = len(masks)
        dims = masks[0].getDimensions()
        for mask in masks:
            if mask.getDimensions() != dims:
                raise ValueError("Masks must have the same dimensions")

        count = np.zeros((dims.getY(), dims.getX()), dtype=int)
        for mm in masks:
            mm = mm.clone()
            crBit = mm.getPlaneBitMask("CR")
            mm &= crBit
            growMasks(mm, self.config.grow, "CR", "CR")
            count[mm.array != 0] += 1

        select = (count == num)
        self.log.info("Found %d overlapping cosmic ray pixels", select.sum())
        for mm in masks:
            mm.array[select] |= mm.getPlaneBitMask("CR")


class ApplyCosmicRayMaskConnections(
    PipelineTaskConnections,
    dimensions=("instrument", "visit", "arm", "spectrograph"),
):
    inputExposure = InputConnection(
        name="postISRCCD",
        doc="Exposure to repair",
        storageClass="Exposure",
        dimensions=("instrument", "visit", "arm", "spectrograph"),
    )
    crMask = InputConnection(
        name="crMask",
        doc="Cosmic ray mask",
        storageClass="Mask",
        dimensions=("instrument", "visit", "arm", "spectrograph"),
    )
    outputExposure = OutputConnection(
        name="calexp",
        doc="Exposure with cosmic rays masked",
        storageClass="Exposure",
        dimensions=("instrument", "visit", "arm", "spectrograph"),
    )

    def __init__(self, *, config=None):
        super().__init__(config=config)
        if not config:
            return
        if not self.config.doApplyCrMask:
            self.prerequisiteInputs.remove("crMask")


class ApplyCosmicRayMaskConfig(PipelineTaskConfig, pipelineConnections=CosmicRayConnections):
    """Configuration for CosmicRayTask"""
    doApplyCrMask = Field(dtype=bool, default=True, doc="Apply cosmic-ray mask to input exposure?")


class ApplyCosmicRayMaskTask(PipelineTask):
    """Apply cosmic-ray mask to an exposure

    This task applies a cosmic-ray mask to an exposure. This is not usually
    something you want to do in a separate task (since it results in an extra
    copy of the image) but there are cases where it is useful (e.g., when you
    need an input for CalibCombineTask).
    """
    ConfigClass: ClassVar[Type[Config]] = ApplyCosmicRayMaskConfig
    config: ApplyCosmicRayMaskConfig

    def run(self, inputExposure: "Exposure", crMask: Mask | None = None) -> Struct:
        """Apply cosmic-ray mask"""
        if self.config.doApplyCrMask:
            if not crMask:
                raise ValueError("Cosmic-ray mask required but not provided")
            inputExposure.mask |= crMask
        return Struct(outputExposure=inputExposure)
