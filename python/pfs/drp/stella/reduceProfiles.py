from typing import Dict, Iterable, List, Set

import numpy as np

from lsst.pipe.base import PipelineTask, PipelineTaskConfig, PipelineTaskConnections
from lsst.pipe.base.connectionTypes import Output as OutputConnection
from lsst.pipe.base.connectionTypes import Input as InputConnection
from lsst.pipe.base.connectionTypes import PrerequisiteInput as PrerequisiteConnection
from lsst.pipe.base import QuantumContext
from lsst.pipe.base.connections import InputQuantizedConnection, OutputQuantizedConnection

from lsst.pex.config import Field, ConfigurableField, ListField
from lsst.pipe.base import Struct
from lsst.afw.image import Exposure
from lsst.geom import Box2I

from pfs.datamodel import FiberStatus, TargetType, CalibIdentity, PfsConfig
from .buildFiberProfiles import BuildFiberProfilesTask
from .calibs import setCalibHeader
from .images import getIndices
from .utils.logging import formatFiberIds
from . import DetectorMap
from .pipelines.measureCentroids import (
    MeasureDetectorMapTask, MeasureDetectorMapConfig, MeasureDetectorMapConnections
)

__all__ = (
    "ProfilesFitDetectorMapConfig",
    "ProfilesFitDetectorMapTask",
    "ReduceProfilesConfig",
    "ReduceProfilesTask",
)


class ProfilesFitDetectorMapConnections(
    MeasureDetectorMapConnections,
    dimensions=("instrument", "visit", "arm", "spectrograph", "profiles_group"),
):
    """Connections for ProfilesFitDetectorMapTask"""
    data = PrerequisiteConnection(
        name="profiles_visits",
        doc="List of bright and dark exposures",
        storageClass="StructuredDataDict",
        dimensions=("instrument", "profiles_group"),
    )


class ProfilesFitDetectorMapConfig(
    MeasureDetectorMapConfig, pipelineConnections=ProfilesFitDetectorMapConnections
):
    pass


class ProfilesFitDetectorMapTask(MeasureDetectorMapTask):
    ConfigClass = ProfilesFitDetectorMapConfig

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
        data = butler.get(inputRefs.data)
        del inputRefs.data

        if inputRefs.exposure.dataId["visit"] in data["dark"]:
            return

        super().runQuantum(butler, inputRefs, outputRefs)


class ReduceProfilesConnections(
    PipelineTaskConnections,
    dimensions=("instrument", "profiles_group", "arm", "spectrograph"),
):
    """Connections for ReduceProfilesTask"""
    exposure = InputConnection(
        name="calexp",
        doc="ISR-processed exposure",
        storageClass="Exposure",
        dimensions=("instrument", "visit", "arm", "spectrograph"),
        multiple=True,
    )
    data = PrerequisiteConnection(
        name="profiles_visits",
        doc="List of bright and dark exposures",
        storageClass="StructuredDataDict",
        dimensions=("instrument", "profiles_group"),
    )
    detectorMap = InputConnection(
        name="detectorMap",
        doc="Detector map",
        storageClass="DetectorMap",
        dimensions=("instrument", "visit", "arm", "spectrograph"),
        multiple=True,
    )
    pfsConfig = PrerequisiteConnection(
        name="pfsConfig",
        doc="Top-end fiber configuration",
        storageClass="PfsConfig",
        dimensions=("instrument", "visit"),
        multiple=True,
    )

    fiberProfiles = OutputConnection(
        name="fiberProfiles_group",
        doc="Fiber profiles for group",
        storageClass="FiberProfileSet",
        dimensions=("instrument", "profiles_group", "arm", "spectrograph"),
    )
    darkFibers = OutputConnection(
        name="profiles_darkFibers",
        doc="Fibers illuminated in the darks but not intentionally in the brights (e.g., broken cobras)",
        storageClass="StructuredDataDict",
        dimensions=("instrument", "profiles_group", "arm", "spectrograph"),
    )


class ReduceProfilesConfig(PipelineTaskConfig, pipelineConnections=ReduceProfilesConnections):
    """Configuration for FiberTrace construction"""
    profiles = ConfigurableField(target=BuildFiberProfilesTask, doc="Build fiber profiles")
    fiberStatus = ListField(
        dtype=str,
        default=["GOOD", "BROKENFIBER", "BLACKSPOT", "BROKENCOBRA"],
        doc="Fiber status for which to build profiles",
    )
    targetType = ListField(
        dtype=str,
        default=[
            "SCIENCE",
            "SKY",
            "FLUXSTD",
            "UNASSIGNED",
            "SUNSS_IMAGING",
            "SUNSS_DIFFUSE",
            "HOME",
            "BLACKSPOT",
        ],
        doc="Target type for which to build profiles",
    )
    replaceFibers = ListField(dtype=int, default=[], doc="Replace the profiles for these fibers")
    replaceNearest = Field(dtype=int, default=2, doc="Replace profiles with average of this many near fibers")
    darkFiberWidth = Field(dtype=int, default=3, doc="Width around fibers to measure dark subtraction")
    darkMask = ListField(
        dtype=str,
        default=["BAD", "SAT", "CR", "NO_DATA"],
        doc="Mask planes to ignore when subtracting darks",
    )
    darkLitThreshold = Field(
        dtype=float,
        default=0.05,
        doc=(
            "Minimum flux of a fiber in the (mean) dark, relative to the median flux of the fibers exposed "
            "in the bright exposures, for the fiber to be considered illuminated in the darks"
        ),
    )
    darkIntendedRatio = Field(
        dtype=float,
        default=1.5,
        doc=(
            "Minimum ratio of bright to (mean) dark flux, relative to the expected ratio for a fiber that "
            "can't be hidden, for a fiber illuminated in the darks to be considered intentionally "
            "illuminated in the bright exposure (rather than unable to be hidden); the inverse is the "
            "maximum ratio for such a fiber to be considered hidden in the bright exposure. The expected "
            "ratio is the ratio of exposure times if available, or else the median ratio of all fibers "
            "illuminated in the darks"
        ),
    )
    brightLitThreshold = Field(
        dtype=float,
        default=0.05,
        doc=(
            "Minimum flux of a fiber in a bright exposure, relative to the median flux of the fibers exposed "
            "in the bright exposures, for the fiber to be fit; fibers the pfsConfig claims are exposed but "
            "which are fainter than this in all bright exposures are not fit"
        ),
    )

    def setDefaults(self):
        super().setDefaults()
        self.profiles.doBlindFind = False  # We have good detectorMaps and pfsConfig, so we know what's where
        self.profiles.profileOversample = 3
        self.profiles.profileRejIter = 0


def getIlluminatedFibers(pfsConfig: PfsConfig, actual=True) -> np.ndarray:
    """Return the list of illuminated fibers

    Parameters
    ----------
    pfsConfig : `pfs.datamodel.PfsConfig`
        Fiber configuration.
    actual : `bool`, optional
        Use actual fiber positions, rather than nominal/intended and
        fiberStatus/targetType?

    Returns
    -------
    fiberId : `numpy.ndarray` of `int`
        List of fiber identifiers.
    """
    position = pfsConfig.pfiCenter if actual else pfsConfig.pfiNominal
    select = np.logical_and.reduce(np.isfinite(position), axis=1)
    if not actual:
        select &= (pfsConfig.fiberStatus != FiberStatus.BLACKSPOT)
        select &= (pfsConfig.targetType != TargetType.BLACKSPOT)
    return pfsConfig.fiberId[select]


class ReduceProfilesTask(PipelineTask):
    """Task to construct the fiber trace"""
    ConfigClass = ReduceProfilesConfig
    _DefaultName = "reduceProfiles"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.makeSubtask("profiles")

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
        data = butler.get(inputRefs.data)
        brightIds = set(data["bright"])
        darkIds = set(data["dark"])

        brightList = {}
        darkList = {}
        for ref in inputRefs.exposure:
            expId = ref.dataId["visit"]
            if expId in darkIds:
                darkList[expId] = butler.get(ref)
                darkIds.remove(expId)
            elif expId in brightIds:
                brightList[expId] = butler.get(ref)
                brightIds.remove(expId)
            else:
                raise RuntimeError(f"Exposure {expId} not in bright or dark list")
        if brightIds or darkIds:
            raise RuntimeError(f"Unmatched bright or dark exposures: bright={brightIds}, dark={darkIds}")
        pfsConfigList = {ref.dataId["visit"]: butler.get(ref) for ref in inputRefs.pfsConfig}
        detectorMapList = {ref.dataId["visit"]: butler.get(ref) for ref in inputRefs.detectorMap}

        expId = min(brightList.keys())

        identity = CalibIdentity(
            visit0=expId,
            arm=outputRefs.fiberProfiles.dataId["arm"],
            spectrograph=outputRefs.fiberProfiles.dataId["spectrograph"],
            obsDate=brightList[expId].visitInfo.getDate().toPython().isoformat(),
        )

        outputs = self.run(
            identity=identity,
            brightList=brightList,
            darkList=darkList,
            pfsConfigList=pfsConfigList,
            detectorMapList=detectorMapList,
        )
        butler.put(outputs, outputRefs)

    def run(
        self,
        identity: CalibIdentity,
        brightList: Dict[int, Exposure],
        darkList: Dict[int, Exposure],
        pfsConfigList: Dict[int, PfsConfig],
        detectorMapList: Dict[int, DetectorMap],
    ) -> Struct:
        """Construct the ``fiberProfiles`` calib

        Parameters
        ----------
        identity : `pfs.datamodel.CalibIdentity`
            Identity for the profiles.
        brightList : `dict` [`int`, `lsst.afw.image.Exposure`]
            Bright exposures (fibers of interest exposed), indexed by expId.
        darkList : `dict` [`int`, `lsst.afw.image.Exposure`]
            Dark exposures (all fibers hidden), indexed by expId.
        pfsConfigList : `dict` [`int`, `pfs.datamodel.PfsConfig`]
            Top-end fiber configurations, indexed by expId.
        detectorMapList : `dict` [`int`, `pfs.drp.stella.DetectorMap`]
            Detector maps, indexed by expId.

        Returns
        -------
        outputs : `lsst.pipe.base.Struct`
            Struct with the following elements:

            ``fiberProfiles``
                Fiber profiles (`pfs.drp.stella.FiberProfileSet`).
            ``darkFibers``
                Fibers illuminated in the darks but not intentionally in the
                bright exposures (`dict` with key ``fiberId``: `list` of
                `int`).
        """
        for expId in pfsConfigList:
            pfsConfigList[expId] = pfsConfigList[expId].select(spectrograph=identity.spectrograph)

        # Measure the flux of each fiber in the bright exposures, before dark subtraction
        brightFlux = self.measureBrightFlux(brightList, pfsConfigList, detectorMapList)

        # Get the fibers that are illuminated in the darks but not intentionally in the bright exposures
        # (e.g., broken cobras). These are used to scale the darks, and are not included in the profiles.
        darkFibers = self.findDarkFibers(brightList, darkList, pfsConfigList, detectorMapList, brightFlux)
        allDarkFibers = set().union(*darkFibers.values())

        for expId in brightList:
            self.subtractDarks(
                brightList[expId], detectorMapList[expId], darkList.values(), darkFibers[expId]
            )

        # Get the union of all available fiberIds
        fibers = set()
        fiberStatus = [FiberStatus.fromString(fs) for fs in self.config.fiberStatus]
        targetType = [TargetType.fromString(tt) for tt in self.config.targetType]
        for expId in brightList:
            pfsConfig = pfsConfigList[expId]
            fibers.update(pfsConfig.select(fiberStatus=fiberStatus, targetType=targetType).fiberId)

        if darkList:
            # Select only fibers that are not hidden (i.e., finite pfiCenter)
            exposedFibers = set()
            for expId in brightList:
                exposedFibers.update(getIlluminatedFibers(pfsConfigList[expId], actual=True))
            fibers.intersection_update(exposedFibers)

            # Remove fibers that are in the darks
            fibers.difference_update(allDarkFibers)

        # Remove fibers that are not illuminated in the bright exposures, whatever the pfsConfig says
        # (e.g., a hidden fiber given a finite pfiCenter). Fitting them would make MergeFiberProfilesTask
        # consider their illuminated neighbors too close to another fiber.
        unlit = self.findUnlitFibers(brightFlux) & fibers
        if unlit:
            self.log.warning(
                "Fibers not illuminated in the bright exposures; not fitting: %s", formatFiberIds(unlit)
            )
            fibers.difference_update(unlit)

        fiberId = np.array(list(sorted(fibers)))

        pfsConfigList = {
            expId: pfsConfig.select(fiberId=fiberId) for expId, pfsConfig in pfsConfigList.items()
        }

        result = self.profiles.runMultiple(
            list(brightList.values()),
            identity,
            [detectorMapList[expId] for expId in brightList],
            [pfsConfigList[expId].select(fiberId=fiberId) for expId in brightList],
        )
        profiles = result.profiles
        profiles.replaceFibers(self.config.replaceFibers, self.config.replaceNearest)

        header = profiles.metadata
        setCalibHeader(header, "fiberProfiles", brightList, identity.toDict())
        # Clobber any existing CALIB_DARK_*
        names = list(header.keys())
        for key in names:
            if key.startswith("CALIB_DARK_"):
                header.remove(key)
        # Set new CALIB_DARK_*
        for ii, vv in enumerate(sorted(set(darkList.keys()))):
            header[f"CALIB_DARK_{ii}"] = vv

        # Fibers illuminated in the darks, for MergeFiberProfilesTask
        darkFiberData = dict(fiberId=sorted(int(ff) for ff in allDarkFibers))

        return Struct(fiberProfiles=profiles, darkFibers=darkFiberData)

    def measureFiberFlux(
        self, exposure: Exposure, detectorMap: DetectorMap, fiberId: np.ndarray
    ) -> np.ndarray:
        """Measure the flux of fibers in an exposure

        For each row, we sum the pixels within ``darkFiberWidth`` of the
        fiber center, and take the median over rows.

        Parameters
        ----------
        exposure : `lsst.afw.image.Exposure`
            Exposure to measure.
        detectorMap : `pfs.drp.stella.DetectorMap`
            Detector map.
        fiberId : `numpy.ndarray` of `int`
            Fiber identifiers to measure.

        Returns
        -------
        flux : `numpy.ndarray` of `float`
            Flux for each fiber (NaN if it can't be measured).
        """
        image = exposure.image.array
        bad = (exposure.mask.array & exposure.mask.getPlaneBitMask(self.config.darkMask)) != 0
        bad |= ~np.isfinite(image)
        height, width = image.shape
        offsets = np.arange(-self.config.darkFiberWidth + 1, self.config.darkFiberWidth)
        rows = np.arange(height)
        flux = np.full(len(fiberId), np.nan, dtype=float)
        for ii, ff in enumerate(fiberId):
            xCenter = detectorMap.getXCenter(int(ff))
            useRows = np.isfinite(xCenter)
            columns = np.zeros((height, offsets.size), dtype=int)
            columns[useRows] = np.rint(xCenter[useRows]).astype(int)[:, np.newaxis] + offsets
            useRows &= np.all((columns >= 0) & (columns < width), axis=1)
            if not np.any(useRows):
                continue
            rr = rows[useRows][:, np.newaxis]
            cc = columns[useRows]
            rowFlux = np.where(np.any(bad[rr, cc], axis=1), np.nan, np.sum(image[rr, cc], axis=1))
            if np.any(np.isfinite(rowFlux)):
                flux[ii] = np.nanmedian(rowFlux)
        return flux

    def measureBrightFlux(
        self,
        brightList: Dict[int, Exposure],
        pfsConfigList: Dict[int, PfsConfig],
        detectorMapList: Dict[int, DetectorMap],
    ) -> Struct:
        """Measure the flux of each fiber in the bright exposures

        Parameters
        ----------
        brightList : `dict` [`int`, `lsst.afw.image.Exposure`]
            Bright exposures (fibers of interest exposed), indexed by expId.
        pfsConfigList : `dict` [`int`, `pfs.datamodel.PfsConfig`]
            Top-end fiber configurations, indexed by expId.
        detectorMapList : `dict` [`int`, `pfs.drp.stella.DetectorMap`]
            Detector maps, indexed by expId.

        Returns
        -------
        fiberId : `numpy.ndarray` of `int`
            Fiber identifiers measured.
        flux : `dict` [`int`, `numpy.ndarray` of `float`]
            Flux of each fiber, indexed by expId.
        reference : `float`
            Median flux of the fibers that the pfsConfig says are exposed in
            the bright exposures (NaN if it can't be measured).
        """
        firstBright = min(brightList.keys())
        fiberId = np.array(
            sorted(set(detectorMapList[firstBright].fiberId) & set(pfsConfigList[firstBright].fiberId)),
            dtype=int,
        )
        flux = {
            expId: self.measureFiberFlux(bright, detectorMapList[expId], fiberId)
            for expId, bright in brightList.items()
        }
        exposed = [
            flux[expId][np.isin(fiberId, getIlluminatedFibers(pfsConfigList[expId], actual=True))]
            for expId in brightList
        ]
        exposed = np.concatenate(exposed)
        reference = np.nanmedian(exposed) if np.any(np.isfinite(exposed)) else np.nan
        if not np.isfinite(reference) or reference <= 0:
            self.log.warning("Unable to measure reference flux in the bright exposures")
            reference = np.nan
        return Struct(fiberId=fiberId, flux=flux, reference=reference)

    def findUnlitFibers(self, brightFlux: Struct) -> Set[int]:
        """Find fibers that are not illuminated in any bright exposure

        Parameters
        ----------
        brightFlux : `lsst.pipe.base.Struct`
            Flux of fibers in the bright exposures, from
            ``measureBrightFlux``.

        Returns
        -------
        unlit : `set` of `int`
            Fibers whose flux is below ``brightLitThreshold`` times the
            reference flux in every bright exposure. Fibers whose flux can't
            be measured are not included.
        """
        if not np.isfinite(brightFlux.reference):
            return set()
        flux = np.array(list(brightFlux.flux.values()))
        threshold = self.config.brightLitThreshold*brightFlux.reference
        unlit = np.all(np.isfinite(flux) & (flux < threshold), axis=0)
        return set(brightFlux.fiberId[unlit].tolist())

    def findDarkFibers(
        self,
        brightList: Dict[int, Exposure],
        darkList: Dict[int, Exposure],
        pfsConfigList: Dict[int, PfsConfig],
        detectorMapList: Dict[int, DetectorMap],
        brightFlux: Struct,
    ) -> Dict[int, Set[int]]:
        """Find the fibers illuminated in the darks

        We measure which fibers are illuminated in the darks from the data,
        rather than trusting the pfsConfig (PIPE2D-2034). A fiber illuminated
        in the darks may be one that can't be hidden (e.g., a broken cobra),
        in which case its flux in the bright exposure should be the dark flux
        multiplied by a scale factor common to all such fibers; or it may be
        one that was only partially hidden in the darks and is intentionally
        illuminated in the bright exposure, in which case its bright flux is
        larger. We assume that most fibers illuminated in the darks are of the
        former kind, and identify those of the latter kind by their large
        bright/dark flux ratio. Fibers with a small ratio (illuminated in the
        darks but hidden in the bright exposure) are also excluded, as they
        would bias the dark scaling. The expected ratio for a fiber that
        can't be hidden is the ratio of the exposure times; if that isn't
        available, we use the median ratio, which assumes that most fibers
        illuminated in the darks can't be hidden.

        Parameters
        ----------
        brightList : `dict` [`int`, `lsst.afw.image.Exposure`]
            Bright exposures (fibers of interest exposed), indexed by expId.
        darkList : `dict` [`int`, `lsst.afw.image.Exposure`]
            Dark exposures (all fibers hidden), indexed by expId.
        pfsConfigList : `dict` [`int`, `pfs.datamodel.PfsConfig`]
            Top-end fiber configurations, indexed by expId.
        detectorMapList : `dict` [`int`, `pfs.drp.stella.DetectorMap`]
            Detector maps, indexed by expId.
        brightFlux : `lsst.pipe.base.Struct`
            Flux of fibers in the bright exposures, from
            ``measureBrightFlux``.

        Returns
        -------
        darkFibers : `dict` [`int`, `set` of `int`]
            For each bright exposure, the fibers that are illuminated in the
            darks but not intentionally in the bright exposure.
        """
        if not darkList:
            return {expId: set() for expId in brightList}

        firstBright = min(brightList.keys())
        fiberId = brightFlux.fiberId
        reference = brightFlux.reference
        if not np.isfinite(reference):
            self.log.warning("Not identifying fibers illuminated in the darks")
            return {expId: set() for expId in brightList}

        darkFlux = np.mean(
            [
                self.measureFiberFlux(dark, detectorMapList.get(expId, detectorMapList[firstBright]), fiberId)
                for expId, dark in darkList.items()
            ],
            axis=0,
        )
        darkTime = np.mean([dark.visitInfo.getExposureTime() for dark in darkList.values()])

        darkLit = np.isfinite(darkFlux) & (darkFlux > self.config.darkLitThreshold*reference)
        self.log.info(
            "%d fibers illuminated in the darks (reference flux %.1f): %s",
            darkLit.sum(), reference, fiberId[darkLit].tolist(),
        )
        configLit = set()
        for expId in darkList:
            configLit.update(getIlluminatedFibers(pfsConfigList[expId], actual=True).tolist())
        disagree = configLit.symmetric_difference(fiberId[darkLit].tolist())
        if disagree:
            self.log.warning(
                "pfsConfig disagrees with the data about fibers illuminated in the darks: %s",
                sorted(disagree),
            )

        darkFibers = {}
        for expId in brightList:
            ratio = brightFlux.flux[expId][darkLit]/darkFlux[darkLit]
            median = np.nanmedian(ratio) if np.any(np.isfinite(ratio)) else np.nan
            scale = brightList[expId].visitInfo.getExposureTime()/darkTime
            if np.isfinite(scale) and scale > 0:
                if np.isfinite(median) and not (
                    scale/self.config.darkIntendedRatio <= median <= scale*self.config.darkIntendedRatio
                ):
                    self.log.warning(
                        "Median bright/dark flux ratio (%.3f) in exposure %d differs from the exposure "
                        "time ratio (%.3f): is the lamp stable?",
                        median, expId, scale,
                    )
            else:
                scale = median
            intended = ratio > self.config.darkIntendedRatio*scale
            hidden = ~(ratio >= scale/self.config.darkIntendedRatio) & ~intended  # Includes NaN
            if np.any(intended):
                self.log.info(
                    "Fibers in the darks that are intentionally illuminated in exposure %d: %s",
                    expId, fiberId[darkLit][intended].tolist(),
                )
            if np.any(hidden):
                self.log.warning(
                    "Fibers in the darks that are (partly) hidden in exposure %d; "
                    "dark subtraction will leave a negative residual: %s",
                    expId, fiberId[darkLit][hidden].tolist(),
                )
            darkFibers[expId] = set(fiberId[darkLit][~intended & ~hidden].tolist())
            if np.any(darkLit) and not darkFibers[expId]:
                self.log.warning(
                    "All fibers illuminated in the darks are classified as intentionally illuminated or "
                    "hidden in exposure %d; no dark subtraction will be performed",
                    expId,
                )
        return darkFibers

    def subtractDarks(
        self,
        exposure: Exposure,
        detectorMap: DetectorMap,
        darkList: List[Exposure],
        fiberId: Iterable[int],
    ) -> None:
        """Subtract darks from an exposure

        We subtract a linear combination of darks from the exposure.

        Parameters
        ----------
        exposure : `lsst.afw.image.Exposure`
            Exposure from which to subtract darks (modified).
        detectorMap : `pfs.drp.stella.DetectorMap`
            Detector map.
        darkList : list of `lsst.afw.image.Exposure`
            List of dark exposures.
        darkFibers : iterable of `int`
            Fiber identifiers that are illuminated in the darks.
        """
        if not darkList:
            self.log.warn("No darks provided; not performing dark subtraction")
            return
        if not fiberId:
            self.log.warning("No fibers illuminated in the darks; not performing dark subtraction")
            return

        select = self.maskFibers(exposure.getBBox(), detectorMap, fiberId, self.config.darkFiberWidth)
        select &= (exposure.mask.array & exposure.mask.getPlaneBitMask(self.config.darkMask)) == 0
        select &= np.isfinite(exposure.image.array)
        for dark in darkList:
            badBitMask = dark.mask.getPlaneBitMask(self.config.darkMask)
            select &= (dark.mask.array & badBitMask) == 0
            select &= np.isfinite(dark.image.array)

        dataArray = exposure.image.array[select]
        darkArrays = [dark.image.array[select] for dark in darkList]

        numDarks = len(darkList)
        numParams = numDarks + 1  # darks plus background
        bgIndex = numDarks
        matrix = np.zeros((numParams, numParams), dtype=float)
        vector = np.zeros(numParams, dtype=float)
        for ii, iDark in enumerate(darkArrays):
            vector[ii] = np.sum(iDark*dataArray)
            matrix[ii, ii] = np.sum(iDark*iDark)
            vector[bgIndex] = np.sum(dataArray)
            matrix[bgIndex, bgIndex] = dataArray.size
            matrix[ii, bgIndex] = matrix[bgIndex, ii] = np.sum(iDark)
            for jj, jDark in enumerate(darkArrays[ii + 1:], ii + 1):
                value = np.sum(iDark*jDark)
                matrix[ii, jj] = value
                matrix[jj, ii] = value

        coeffs = np.linalg.solve(matrix, vector)
        self.log.info("Dark coefficients: %s", coeffs)
        for value, dark in zip(coeffs, darkList):
            exposure.maskedImage.scaledMinus(value, dark.maskedImage)

    def maskFibers(
        self, bbox: Box2I, detectorMap: DetectorMap, fiberId: Iterable[int], radius: int
    ) -> np.ndarray:
        """Mask fibers in an image

        Parameters
        ----------
        bbox : `lsst.geom.Box2I`
            Bounding box of image.
        detectorMap : `pfs.drp.stella.DetectorMap`
            Detector map.
        fiberId : iterable of `int`
            Fiber identifiers.
        radius : `int`
            Radius of mask.

        Returns
        -------
        mask : `numpy.ndarray` of `bool`
            Mask: ``True`` means the pixel is near a fiber.
        """
        mask = np.zeros((bbox.getHeight(), bbox.getWidth()), dtype=bool)
        xx, _ = getIndices(bbox, int)
        for ff in fiberId:
            xCenter = detectorMap.getXCenter(ff)
            mask[np.abs(xx - xCenter[:, np.newaxis]) < radius] = True
        return mask
