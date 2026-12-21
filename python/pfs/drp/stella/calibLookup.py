"""Report which collection provides each calibration for a set of exposures

When reducing with a chain of input collections, a camera without a
calibration certified in the first collection quietly falls back to a
calibration in a later collection (e.g., the production calibrations in
``PFS/defaults``). The functions here reproduce the butler's calibration lookup
for each (visit, camera), and report the collection and RUN that provide each
calibration, so that such fallbacks can be found before reducing.
"""

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

from lsst.daf.butler import Butler, CollectionType, MissingDatasetTypeError, Timespan

__all__ = (
    "CalibLookup",
    "CalibCandidate",
    "flattenCollections",
    "resolveCalib",
    "getReduceExposureCalibs",
    "checkCalibLookup",
)

DataKey = tuple[str | int, ...]  # Values of a dataset type's dimensions (other than instrument)


def getReduceExposureCalibs() -> list[str]:
    """Return the calibrations that ``reduceExposure`` requires

    These are the calibration prerequisites of `ReduceExposureTask` in its
    default configuration (e.g., ``detectorMap_calib``, ``fiberProfiles``,
    ``imagePsf``, ``fiberNorms_calib`` and ``skyNorms_calib``).

    Returns
    -------
    datasetTypes : `list` of `str`
        Names of the calibration dataset types.
    """
    from .reduceExposure import ReduceExposureConfig, ReduceExposureConnections  # Needs cp_pipe

    connections = ReduceExposureConnections(config=ReduceExposureConfig())
    result = []
    for name in connections.prerequisiteInputs:
        connection = getattr(connections, name)
        if connection.isCalibration:
            result.append(connection.name)
    return result


@dataclass(frozen=True)
class CalibCandidate:
    """A calibration dataset that could be found in a collection

    Parameters
    ----------
    run : `str`
        RUN collection in which the dataset is stored.
    timespan : `Timespan` or `None`
        Validity range of the certification, or `None` for a dataset in a RUN
        or TAGGED collection (which is valid at all times).
    """

    run: str
    timespan: Timespan | None


@dataclass(frozen=True)
class CalibLookup:
    """The result of looking up a calibration for an exposure

    Parameters
    ----------
    visit : `int`
        Visit identifier.
    arm : `str`
        Spectrograph arm (``b``, ``r``, ``m`` or ``n``).
    spectrograph : `int`
        Spectrograph module number.
    datasetType : `str`
        Name of the calibration dataset type. The calibration may cover more
        than this camera (e.g., ``skyNorms_calib`` is for all cameras).
    status : `str`
        ``found``, ``missing`` (no calibration in any collection), or
        ``ambiguous`` (more than one certification valid for the visit in the
        first collection that has any; the butler refuses these).
    collection : `str` or `None`
        Collection in the search path that provides the calibration.
    run : `str` or `None`
        RUN collection in which the calibration is stored.
    timespan : `Timespan` or `None`
        Validity range of the certification, or `None` if not certified.
    """

    visit: int
    arm: str
    spectrograph: int
    datasetType: str
    status: str
    collection: str | None = None
    run: str | None = None
    timespan: Timespan | None = None

    @property
    def camera(self) -> str:
        """Camera name (e.g., ``r1``)"""
        return f"{self.arm}{self.spectrograph}"


def flattenCollections(butler: Butler, collections: Iterable[str]) -> list[str]:
    """Flatten collections into the order in which the butler searches them

    Parameters
    ----------
    butler : `Butler`
        Data butler.
    collections : iterable of `str`
        Collections, possibly CHAINED.

    Returns
    -------
    flattened : `list` of `str`
        Non-CHAINED collections, in search order, without repeats.
    """
    result: list[str] = []

    def addCollection(name: str) -> None:
        if butler.registry.getCollectionType(name) == CollectionType.CHAINED:
            for child in butler.registry.getCollectionChain(name):
                addCollection(child)
        elif name not in result:
            result.append(name)

    for name in collections:
        addCollection(name)
    return result


def resolveCalib(
    searchOrder: Sequence[str],
    candidates: dict[str, Sequence[CalibCandidate]],
    timespan: Timespan,
) -> tuple[str, str | None, CalibCandidate | None]:
    """Find the calibration the butler would use for an exposure

    The collections are searched in order. In each collection, the candidates
    are those for the camera; certified candidates must also be valid for the
    exposure (their validity range overlaps its timespan). The first
    collection with a candidate provides the calibration; if it has more than
    one, the lookup is ambiguous.

    Parameters
    ----------
    searchOrder : sequence of `str`
        Non-CHAINED collections, in search order.
    candidates : `dict` [`str`: sequence of `CalibCandidate`]
        Candidates for the camera in each collection.
    timespan : `Timespan`
        Timespan of the exposure.

    Returns
    -------
    status : `str`
        ``found``, ``missing`` or ``ambiguous``.
    collection : `str` or `None`
        Collection providing the calibration (or, if ambiguous, holding the
        conflicting certifications).
    candidate : `CalibCandidate` or `None`
        The calibration found (`None` unless ``status`` is ``found``).
    """
    for collection in searchOrder:
        valid = [
            cc
            for cc in candidates.get(collection, [])
            if cc.timespan is None or cc.timespan.overlaps(timespan)
        ]
        if len(valid) == 1:
            return "found", collection, valid[0]
        if len(valid) > 1:
            return "ambiguous", collection, None
    return "missing", None, None


def checkCalibLookup(
    repo: str,
    collections: Sequence[str],
    where: str,
    datasetTypes: Sequence[str] | None = None,
    rawCollections: Sequence[str] = ("PFS/raw/sps",),
    instrument: str = "PFS",
) -> list[CalibLookup]:
    """Report which collection provides each calibration for each exposure

    Parameters
    ----------
    repo : `str`
        URI of the butler repository.
    collections : sequence of `str`
        Input collections, in the order given to ``pipetask -i``.
    where : `str`
        Data query (as for ``pipetask -d``) selecting the exposures.
    datasetTypes : sequence of `str`, optional
        Calibration dataset types to look up. Defaults to those that
        ``reduceExposure`` requires (`getReduceExposureCalibs`).
    rawCollections : sequence of `str`
        Collections containing the raw data, for finding the exposures.
    instrument : `str`
        Instrument name.

    Returns
    -------
    results : `list` of `CalibLookup`
        The lookup for each (visit, camera) and dataset type.
    """
    if datasetTypes is None:
        datasetTypes = getReduceExposureCalibs()
    butler = Butler(repo, writeable=False)
    registry = butler.registry
    searchOrder = flattenCollections(butler, collections)

    # The dimensions that identify each dataset type (other than instrument). A dataset type that isn't
    # registered has no datasets, so its lookups are all missing.
    keyDimensions: dict[str, list[str]] = {}
    for datasetType in datasetTypes:
        try:
            dimensions = registry.getDatasetType(datasetType).dimensions.required
        except MissingDatasetTypeError:
            continue
        keyDimensions[datasetType] = [name for name in dimensions if name != "instrument"]

    def getKey(datasetType: str, dataId) -> DataKey:
        """Values of the dataset type's dimensions in a dataId"""
        return tuple(dataId[name] for name in keyDimensions[datasetType])

    # Candidates for each dataset type, data key and collection
    index: dict[str, dict[DataKey, dict[str, list[CalibCandidate]]]] = {}
    for datasetType in keyDimensions:
        perKey: dict[DataKey, dict[str, list[CalibCandidate]]] = defaultdict(lambda: defaultdict(list))
        for collection in searchOrder:
            if registry.getCollectionType(collection) == CollectionType.CALIBRATION:
                for association in registry.queryDatasetAssociations(
                    datasetType, collection, collectionTypes={CollectionType.CALIBRATION}
                ):
                    ref = association.ref
                    perKey[getKey(datasetType, ref.dataId)][collection].append(
                        CalibCandidate(ref.run, association.timespan)
                    )
            else:
                for ref in registry.queryDatasets(datasetType, collections=[collection], findFirst=True):
                    perKey[getKey(datasetType, ref.dataId)][collection].append(CalibCandidate(ref.run, None))
        index[datasetType] = perKey

    dataIds = registry.queryDataIds(
        ["visit", "arm", "spectrograph"],
        datasets="raw",
        collections=list(rawCollections),
        where=where,
        instrument=instrument,
    ).expanded()

    results: list[CalibLookup] = []
    for dataId in sorted(set(dataIds), key=lambda di: (di["visit"], di["arm"], di["spectrograph"])):
        visit = dataId["visit"]
        arm = dataId["arm"]
        spectrograph = dataId["spectrograph"]
        timespan = dataId.records["visit"].timespan
        if timespan is None:
            raise RuntimeError(f"Visit {visit} has no timespan, so its calibrations can't be looked up")
        for datasetType in datasetTypes:
            candidates = (
                index[datasetType].get(getKey(datasetType, dataId), {}) if datasetType in index else {}
            )
            status, collection, found = resolveCalib(searchOrder, candidates, timespan)
            results.append(
                CalibLookup(
                    visit=visit,
                    arm=arm,
                    spectrograph=spectrograph,
                    datasetType=datasetType,
                    status=status,
                    collection=collection,
                    run=found.run if found else None,
                    timespan=found.timespan if found else None,
                )
            )
    return results
