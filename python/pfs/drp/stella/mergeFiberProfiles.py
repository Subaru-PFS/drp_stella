from typing import List, Optional, Set

from lsst.pex.config import Field

from lsst.daf.butler import DataCoordinate, DatasetRef, Registry
from lsst.pipe.base import Struct
from lsst.pipe.base import PipelineTask, PipelineTaskConfig, PipelineTaskConnections
from lsst.pipe.base.connectionTypes import Output as OutputConnection
from lsst.pipe.base.connectionTypes import Input as InputConnection
from lsst.pipe.base.connectionTypes import PrerequisiteInput as PrerequisiteConnection
from lsst.pipe.base import QuantumContext
from lsst.pipe.base.connections import InputQuantizedConnection, OutputQuantizedConnection

from pfs.datamodel import TargetType, PfsConfig
from .fiberProfileSet import FiberProfileSet
from .reduceProfiles import getIlluminatedFibers
from .utils.logging import formatFiberIds


def lookupProfilesPfsConfig(
    datasetType: str, registry: Registry, dataId: DataCoordinate, collections: List[str]
) -> List[DatasetRef]:
    """Look up pfsConfigs

    This lookup function finds the pfsConfigs for a profiles_run.
    This requires doing a JOIN against the profiles_visits table,
    which the butler doesn't do automatically; so we do it manually.
    Without this, the butler attempts to get all possible pfsConfigs
    in the registry.

    Parameters
    ----------
    datasetType : `str`
        The dataset type to look up.
    registry : `lsst.daf.butler.Registry`
        The butler registry.
    dataId : `lsst.daf.butler.DataCoordinate`
        The data identifier.
    collections : `list` of `str`
        The collections to search.

    Returns
    -------
    refs : `list` of `lsst.daf.butler.DatasetRef`
        The references to the bias or dark frame.
    """
    results = registry.queryDimensionRecords("profiles_visits", dataId=dataId)
    visitList = [row.visit for row in results]
    refs = registry.queryDatasets(
        datasetType,
        collections=collections,
        where="visit IN (visitList)",
        bind=dict(visitList=visitList),
        instrument=dataId["instrument"],
    )
    return list(refs)


class MergeFiberProfilesConnections(
    PipelineTaskConnections,
    dimensions=("instrument", "profiles_run", "arm", "spectrograph"),
):
    """Connections for MergeFiberProfilesTask"""
    profiles = InputConnection(
        name="fiberProfiles_group",
        doc="Fiber profiles for individual groups",
        dimensions=("instrument", "profiles_run", "profiles_group", "arm", "spectrograph"),
        storageClass="FiberProfileSet",
        multiple=True,
    )
    darkFibers = InputConnection(
        name="profiles_darkFibers",
        doc="Fibers illuminated in the darks but not intentionally in the brights, for individual groups",
        dimensions=("instrument", "profiles_run", "profiles_group", "arm", "spectrograph"),
        storageClass="StructuredDataDict",
        multiple=True,
    )
    data = PrerequisiteConnection(
        name="profiles_visits",
        doc="List of bright and dark exposures",
        storageClass="StructuredDataDict",
        dimensions=("instrument", "profiles_group"),
        multiple=True,
    )
    pfsConfig = PrerequisiteConnection(
        name="pfsConfig",
        doc="PFS fiber configuration",
        dimensions=("instrument", "visit"),
        storageClass="PfsConfig",
        multiple=True,
        lookupFunction=lookupProfilesPfsConfig,
    )

    merged = OutputConnection(
        name="fiberProfiles",
        doc="Merged fiber profiles",
        dimensions=("instrument", "arm", "spectrograph"),
        storageClass="FiberProfileSet",
        isCalibration=True,
    )


class MergeFiberProfilesConfig(PipelineTaskConfig, pipelineConnections=MergeFiberProfilesConnections):
    """Configuration for MergeFiberProfilesTask"""
    fiberInfluence = Field(dtype=int, default=3,
                           doc="Number of fibers around an illuminated fiber whose profiles are influenced")
    replaceNearest = Field(dtype=int, default=3, doc="Number of nearest good fibers to use for replacement")


class MergeFiberProfilesTask(PipelineTask):
    """Merge fiber profiles"""
    ConfigClass = MergeFiberProfilesConfig
    _DefaultName = "mergeFiberProfiles"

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
        spectrograph = outputRefs.merged.dataId["spectrograph"]

        profiles = {ref.dataId["profiles_group"]: butler.get(ref) for ref in inputRefs.profiles}
        darkFiberData = {ref.dataId["profiles_group"]: butler.get(ref) for ref in inputRefs.darkFibers}
        data = {ref.dataId["profiles_group"]: butler.get(ref) for ref in inputRefs.data}
        pfsConfigs = {ref.dataId["visit"]: butler.get(ref) for ref in inputRefs.pfsConfig}
        brightConfigs = [[pfsConfigs[expId] for expId in data[group]["bright"]] for group in profiles]
        darkConfigs = [[pfsConfigs[expId] for expId in data[group]["dark"]] for group in profiles]
        darkFibers = [set(darkFiberData[group]["fiberId"]) for group in profiles]

        results = self.run(
            list(profiles.values()), brightConfigs, darkConfigs, spectrograph, darkFibers=darkFibers
        )
        butler.put(results.merged, outputRefs.merged)

    def run(
        self,
        profiles: List[FiberProfileSet],
        brightConfigs: List[List[PfsConfig]],
        darkConfigs: List[List[PfsConfig]],
        spectrograph: int,
        badFibers: List[int] = None,
        darkFibers: Optional[List[Optional[Set[int]]]] = None,
    ) -> FiberProfileSet:
        """Merge fiber profiles

        Parameters
        ----------
        profiles : list of `FiberProfileSet`
            Fiber profiles to merge.
        brightConfigs : list of list of `PfsConfig`
            Bright fiber configurations for each profile.
        darkConfigs : list of `int`
            Dark fiber configurations for each profile.
        spectrograph : `int`
            Spectrograph number (1..4).
        badFibers : list of `int`, optional
            Fibers to replace in the merged profiles.
        darkFibers : list of (`set` of `int` or `None`), optional
            Fibers illuminated in the darks but not intentionally in the
            bright exposures, as measured by ``ReduceProfilesTask``, for each
            profile. If not provided (or `None` for a profile), we use the
            ``darkConfigs`` instead.

        Returns
        -------
        merged : `FiberProfileSet`
            Merged fiber profiles.
        """
        if badFibers is None:
            badFibers = []

        # Dump everything but the first
        brightConfigs = [groupConfigs[0].select(spectrograph=spectrograph) for groupConfigs in brightConfigs]
        darkConfigs = [
            groupConfigs[0].select(spectrograph=spectrograph) if groupConfigs else None
            for groupConfigs in darkConfigs
        ]
        numProfiles = len(profiles)
        assert len(brightConfigs) == numProfiles and len(darkConfigs) == numProfiles  # enforced in runQuantum

        # Fibers that were intended to be exposed
        intended = [set(getIlluminatedFibers(conf, False)) for conf in brightConfigs]

        # Fibers that were exposed that were not intended to be. We prefer the measurement made by
        # ReduceProfilesTask, falling back to the pfsConfig.
        if darkFibers is None:
            darkFibers = [None]*numProfiles
        assert len(darkFibers) == numProfiles
        bad = []
        for darkLit, conf in zip(darkFibers, darkConfigs):
            if darkLit is None:
                darkLit = set(getIlluminatedFibers(conf, True) if conf else [])
            bad.append(set(darkLit))

        # Fibers that were always exposed; probably these are broken cobras, though some might just have had
        # trouble in their one dot-roach of consequence
        alwaysBad = bad[0].copy()
        for bb in bad[1:]:
            alwaysBad &= set(bb)

        # Fibers that were bad when we expected them to be good
        badWhenWanted = [bb & ii for bb, ii in zip(bad, intended)]

        deltas = [dd for dd in range(-self.config.fiberInfluence, self.config.fiberInfluence + 1) if dd != 0]

        tooCloseNormal = set()  # Fibers that were too close to a fiber that was intended to be exposed
        for pp in profiles:
            for ff in pp:
                if any(ff + delta in pp for delta in deltas):
                    tooCloseNormal.add(ff)

        # Fibers near a fiber exposed in the darks. Their profiles may be contaminated by that fiber's light
        # if the dark subtraction is imperfect, so we don't use them to replace other fibers (PIPE2D-2038).
        anyBad = set().union(*bad)
        nearBad = set(ff + delta for ff in anyBad for delta in deltas) - anyBad

        self.log.info("%d fibers alwaysBad: %s", len(alwaysBad), formatFiberIds(alwaysBad))
        self.log.info("%d fibers tooCloseNormal: %s", len(tooCloseNormal), formatFiberIds(tooCloseNormal))
        self.log.info("%d fibers near bad fibers: %s", len(nearBad), formatFiberIds(nearBad))

        good = set()  # Fibers for which we expect we have good profile measurements
        for ii, (pp, bb) in enumerate(zip(profiles, badWhenWanted)):
            thisGood = set()
            for ff in pp:
                if ff not in bb and ff not in tooCloseNormal:
                    thisGood.add(ff)
            self.log.info("%d good fibers in set %d: %s", len(thisGood), ii, formatFiberIds(thisGood))
            good |= thisGood
        self.log.info("%d good fibers: %s", len(good), formatFiberIds(good))

        bad = alwaysBad | tooCloseNormal

        # Get profiles for the fibers we don't have good profiles for
        merged = FiberProfileSet.makeEmpty(
            profiles[0].identity, profiles[0].visitInfo, profiles[0].metadata.deepCopy()
        )
        for ff in bad:
            for pp in profiles:
                if ff in pp:
                    merged[ff] = pp[ff]
                    break

        for pp, bb in zip(profiles, badWhenWanted):
            for ff in pp:
                if ff in good or (ff in bb and ff not in merged):
                    merged[ff] = pp[ff]
        self.log.info("Merged %d fibers", len(merged))

        # Fill in missing fibers
        allFibers = set()
        engFibers = set()
        for conf in brightConfigs:
            allFibers.update(conf.fiberId)
            engFibers.update(conf.select(targetType=TargetType.ENGINEERING).fiberId)
        missing = allFibers - set(merged) - engFibers
        average = merged.average()
        for ff in missing:
            merged[ff] = average.copy()

        # Replace bad fibers with nearest good fibers
        bad |= set(badFibers) | missing
        self.log.info("Replacing %d bad and missing fibers: %s", len(bad), formatFiberIds(bad))
        merged.replaceFibers(bad, self.config.replaceNearest, excludeDonors=nearBad)

        # Propagate metadata
        badKeywords = []
        for key in merged.metadata:
            for prefix in ("CALIB_INPUT_", "CALIB_DARK_", "CALIB_NORM_"):
                if key.startswith(prefix):
                    badKeywords.append(key)
        for key in badKeywords:
            merged.metadata.remove(key)

        for ii, pp in enumerate(profiles):
            for key in pp.metadata:
                if key.startswith("CALIB_INPUT_"):
                    new = key.replace("CALIB_INPUT_", f"CALIB_MERGE_INPUT_{ii}_")
                    merged.metadata[new] = pp.metadata[key]
                elif key.startswith("CALIB_DARK_"):
                    new = key.replace("CALIB_DARK_", f"CALIB_MERGE_DARK_{ii}_")
                    merged.metadata[new] = pp.metadata[key]

        return Struct(merged=merged)
