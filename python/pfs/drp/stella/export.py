import logging
import math
import multiprocessing
import os
from argparse import ArgumentParser
from concurrent.futures import Executor, Future, ProcessPoolExecutor, ThreadPoolExecutor, wait
from functools import partial
from typing import Any, Dict, Iterable, List, Optional, Protocol, Tuple

from lsst.daf.butler import Butler, DataCoordinate, DatasetRef, DimensionRecord, Registry
from lsst.resources import ResourcePath
from lsst.resources.file import FileResourcePath

from .datamodel.pfsTargetSpectra import PfsTargetSpectra
from .lsf import LsfDict

_LOG = logging.getLogger(__name__)
_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"

# Filename templates for copying products directly
COPY_TEMPLATES = dict(
    pfsConfig="pfsConfig/%(day_obs)s/pfsConfig-0x%(pfs_design_id)016x-%(obs_id)06d.fits",
    calexp="images/%(day_obs)s/%(obs_id)06d/calexp-%(obs_id)06d-%(arm)1s%(spectrograph)1d.fits",
    detectorMap=(
        "detectorMap/%(day_obs)s/%(obs_id)06d/detectorMap-%(obs_id)06d-%(arm)1s%(spectrograph)1d.fits"
    ),
    fiberNorms=("fiberNorms/%(day_obs)s/pfsFiberNorms-%(obs_id)06d-%(arm)1s.fits"),
    pfsArm="pfsArm/%(day_obs)s/%(obs_id)06d/pfsArm-%(obs_id)06d-%(arm)1s%(spectrograph)1d.fits",
    pfsArmLsf="pfsArm/%(day_obs)s/%(obs_id)06d/pfsArmLsf-%(obs_id)06d-%(arm)1s%(spectrograph)1d.pickle",
    pfsMerged="pfsMerged/%(day_obs)s/pfsMerged-%(obs_id)06d.fits",
    pfsMergedLsf="pfsMerged/%(day_obs)s/pfsMergedLsf-%(obs_id)06d.pickle",
)

# Filename templates for conglomerated spectra to be split
SPLIT_TEMPLATES = dict(
    pfsCalibrated=(
        "pfsSingle/%(catId)05d/%(tract)05d/%(patch)s/"
        "pfsSingle-%(catId)05d-%(tract)05d-%(patch)s-%(objId)016x-%(obs_id)06d.fits"
    ),
    pfsCoadd=(
        "pfsObject/%(catId)05d/%(tract)05d/%(patch)s/"
        "pfsObject-%(catId)05d-%(tract)05d-%(patch)s-%(objId)016x-"
        "%(nVisit)03d-0x%(pfsVisitHash)016x.fits"
    ),
)

# Filename templates for LSFs of conglomerated spectra to be split
LSF_TEMPLATES = dict(
    pfsCalibratedLsf=(
        "pfsSingle/%(catId)05d/%(tract)05d/%(patch)s/"
        "pfsSingleLsf-%(catId)05d-%(tract)05d-%(patch)s-%(objId)016x-%(obs_id)06d.pickle"
    ),
    pfsCoaddLsf=(
        "pfsObject/%(catId)05d/%(tract)05d/%(patch)s/"
        "pfsObjectLsf-%(catId)05d-%(tract)05d-%(patch)s-%(objId)016x-"
        "%(nVisit)03d-0x%(pfsVisitHash)016x.pickle"
    ),
)


def getRecord(
    dataId: DataCoordinate, dimension: str, registry: Optional[Registry] = None,
) -> Optional[DimensionRecord]:
    """Get record for a particular dimension

    Sometimes records are directly available from the ``dataId``, and sometimes
    we need an extra registry query.

    Parameters
    ----------
    dataId : `DataCoordinate`
        Data identifier.
    dimension : `str`
        Name of dimension.
    registry : `Registry`, optional
        Butler registry.

    Returns
    -------
    record : `DimensionRecord` or None
        Record for dimension of interest, or `None` if it's not available.
    """
    if dataId.hasRecords():
        return dataId.records.get(dimension, None)
    if registry is None:
        return None
    records = registry.queryDimensionRecords(dimension, dataId=dataId)
    if records.count() != 1:
        return None
    return next(iter(records))


def getDataId(registry: Registry, dataId: DataCoordinate) -> Dict[str, Any]:
    """Get Gen2-stye data identifier

    We want a set of key,value pairs that we can use to determine the filename.
    Gen3 puts the interesting keys in a few different records, so we gather
    those together.

    Parameters
    ----------
    registry : `Registry`
        Butler registry.
    dataId : `DataCoordinate`
        Gen3 data identifier.

    Returns
    -------
    result : `dict`
        Gen2-style data identifier.
    """
    result = dict(**dataId.mapping)
    visit = getRecord(dataId, "visit", registry)
    if visit:
        for key, dtype in dict(
            pfs_design_id=int,
            obs_id=int,
            observation_type=str,
            observation_reason=str,
            day_obs=int,
            science_program=str,
            target_name=str,
        ).items():
            result[key] = dtype(getattr(visit, key))
    arm = getRecord(dataId, "arm")
    if arm:
        result["arm"] = arm.name
    spectrograph = getRecord(dataId, "spectrograph")
    if spectrograph:
        result["spectrograph"] = spectrograph.num
    return result


def prepareWrite(target: ResourcePath, clobber: bool = False) -> bool:
    """Prepare to write a file

    We don't write the file, but we check whether the file exists already, and
    create the containing directory.

    Parameters
    ----------
    target : `ResourcePath`
        Filename that will be written.
    clobber : `bool`, optional
        Clobber file if it already exists?

    Returns
    -------
    write : `bool`
        The file should be written.

    Raises
    ------
    `RuntimeError`
        If we are unable to create the containing directory.
    """
    if target.exists():
        if not clobber:
            _LOG.warning("Target file %s already exists, and not configured to clobber", target)
            return False
        target.remove()
        return True
    try:
        target.dirname().mkdir()
    except OSError as exc:
        # Silently ignore mkdir failures due to race conditions
        if not os.path.isdir(target.dirname().ospath):
            raise RuntimeError(f"Failed to create directory {target.dirname()}") from exc
    return True


def transferFile(source: ResourcePath, target: ResourcePath, mode: str, clobber: bool = False):
    """Transfer a file, respecting ``clobber``

    This involves only the filesystem, so it can be done in a separate thread.

    Parameters
    ----------
    source : `ResourcePath`
        File to transfer.
    target : `ResourcePath`
        Destination.
    mode : `str`
        Transfer mode; typically one of "link" or "copy".
    clobber : `bool`, optional
        Clobber file if it already exists? If not, an existing file is left
        alone, with a warning.
    """
    if prepareWrite(target, clobber):
        target.transfer_from(source, mode)


def planTransfer(butler: Butler, ref: DatasetRef, template: str) -> Tuple[ResourcePath, ResourcePath]:
    """Determine the source and target of a transfer

    This involves the butler, so it should be done in the main thread; the
    transfer itself (`transferFile`) only involves the filesystem, so it can
    be done in a separate thread.

    Parameters
    ----------
    butler : `Butler`
        Data butler; holds the original dataset.
    ref : `DatasetRef`
        Reference to dataset of interest. If its data ID has records (e.g.,
        from ``queryDatasets(...).expanded()``), no registry query is needed.
    template : `str`
        Filename template for the copy.

    Returns
    -------
    source : `ResourcePath`
        Location of the original dataset.
    target : `ResourcePath`
        Location of the copy.
    """
    source = butler.getURI(ref)
    dataId = getDataId(butler.registry, ref.dataId)
    return source, ResourcePath(template % dataId)


class FitsWriteable(Protocol):
    """How to identify an object that we can write to FITS"""

    def writeFits(self, filename: str):
        pass


def writeObject(obj: FitsWriteable, target: ResourcePath, clobber: bool) -> bool:
    """Write object to FITS file

    The file is written under a temporary name and then renamed, so an
    interrupted write doesn't leave a truncated file (which a re-run without
    ``clobber`` would skip).

    Parameters
    ----------
    obj : has ``writeFits`` method
        Object that can be written as FITS.
    target : `ResourcePath`
        Target filename.
    clobber : `bool`
        Clobber file if it already exists?

    Returns
    -------
    written : `bool`
        Whether the file was written.
    """
    if not prepareWrite(target, clobber):
        return False
    dirname, basename = os.path.split(target.ospath)
    temp = os.path.join(dirname, f".tmp{os.getpid()}-{basename}")  # Same filesystem, so rename is atomic
    try:
        obj.writeFits(temp)
        os.replace(temp, target.ospath)
    except BaseException:
        if os.path.exists(temp):
            os.remove(temp)
        raise
    return True


def splitSpectra(
    butler: Butler,
    spectraRef: DatasetRef,
    lsfDataset: str,
    spectrumTemplate: str,
    lsfTemplate: str,
    dataId: Optional[Dict[str, Any]],
    clobber: bool,
    chunk: int = 0,
    numChunks: int = 1,
) -> int:
    """Split conglomeration of spectra into individual files

    Writing the individual files is CPU-bound (it's dominated by the
    construction of the FITS headers in astropy), so to go faster, run
    several of these in separate processes. A large container may be split
    between processes using ``chunk`` and ``numChunks``.

    Parameters
    ----------
    butler : `Butler`
        Data butler.
    spectraRef : `DatasetRef`
        Reference to dataset containing spectra.
    lsfDataset : `str`
        Name of dataset containing LSFs.
    spectrumTemplate : `str`
        Filename template for each spectrum.
    lsfTemplate : `str`
        Filename template for each LSF.
    dataId : `dict`, optional
        Gen2-style data identifier. If `None`, it will be determined from
        ``spectraRef``.
    clobber : `bool`
        Clobber file if it already exists?
    chunk : `int`, optional
        Index of the chunk of the targets to write.
    numChunks : `int`, optional
        Number of chunks into which to divide the targets; the targets written
        are ``list(spectra)[chunk::numChunks]``.

    Returns
    -------
    numWritten : `int`
        Number of spectra written.
    """
    spectra: PfsTargetSpectra = butler.get(spectraRef)
    lsf: LsfDict = butler.get(lsfDataset, spectraRef.dataId)
    if dataId is None:
        dataId = getDataId(butler.registry, spectraRef.dataId)
    numWritten = 0
    for target in list(spectra)[chunk::numChunks]:
        spectrum = spectra[target]
        identity = dataId.copy()
        identity.update(spectrum.getIdentity())
        if writeObject(spectrum, ResourcePath(spectrumTemplate % identity), clobber):
            numWritten += 1
        writeObject(lsf[target], ResourcePath(lsfTemplate % identity), clobber)
    return numWritten


# The butler used by worker processes, set by _initWorker
_workerButler: Optional[Butler] = None


def _initWorker(butler: Butler, logLevel: int):
    """Initialize a worker process

    Parameters
    ----------
    butler : `Butler`
        Data butler. A `Butler` is pickled as its configuration, so the worker
        gets its own connection to the registry.
    logLevel : `int`
        Logging level.
    """
    global _workerButler
    _workerButler = butler
    logging.basicConfig(level=logLevel, format=_LOG_FORMAT)


def _splitWorker(*args, **kwargs) -> int:
    """Run `splitSpectra` in a worker process

    The arguments are those of `splitSpectra`, without the ``butler``.
    """
    assert _workerButler is not None, "Worker not initialized"
    return splitSpectra(_workerButler, *args, **kwargs)


class _SerialExecutor(Executor):
    """An `Executor` that runs everything immediately, in the calling thread

    This avoids the overheads of a pool when running with a single process.
    """

    def submit(self, func, /, *args, **kwargs) -> Future:
        # Exceptions propagate immediately (fail fast, and don't swallow Ctrl-C)
        future: Future = Future()
        future.set_result(func(*args, **kwargs))
        return future


def queryRefs(butler: Butler, dataset: str, where: Optional[str]) -> List[DatasetRef]:
    """Find datasets, with expanded data IDs

    The data IDs are expanded (i.e., they include the dimension records) so
    that `getDataId` doesn't need to query the registry for each dataset.

    Parameters
    ----------
    butler : `Butler`
        Data butler.
    dataset : `str`
        Name of dataset type.
    where : `str`, optional
        Query expression.

    Returns
    -------
    refs : `list` of `DatasetRef`
        References to the datasets.
    """
    return list(butler.registry.queryDatasets(dataset, where=where, findFirst=True).expanded())


def getChunking(sizes: Iterable[int], processes: int) -> List[int]:
    """Determine how many chunks to split each container into

    We want the work to be shared evenly between the processes, so we split
    the containers that would otherwise dominate the run time. Most of the
    time, there are enough containers that none need be split; but if there
    are only a few, splitting them lets us use all the processes.

    Parameters
    ----------
    sizes : iterable of `int`
        Sizes of the containers (e.g., file size; only the relative values
        matter).
    processes : `int`
        Number of processes.

    Returns
    -------
    numChunks : `list` of `int`
        Number of chunks for each container.
    """
    sizes = list(sizes)
    total = sum(sizes)
    if processes <= 1 or total <= 0:
        return [1]*len(sizes)
    maxSize = total/(2*processes)  # Allows for some imbalance in the sizes
    return [min(processes, max(1, math.ceil(size/maxSize))) for size in sizes]


def getSize(uri: ResourcePath) -> int:
    """Return the size of a file, or zero if that's not available

    Parameters
    ----------
    uri : `ResourcePath`
        Location of file.

    Returns
    -------
    size : `int`
        Size of the file (bytes), or zero if that's not available.
    """
    try:
        return uri.size()
    except Exception:
        return 0


def run(
    butler: Butler,
    base: str,
    visits: Optional[str] = None,
    objects: Optional[str] = None,
    mode: str = "link",
    clobber: bool = False,
    processes: int = 1,
):
    """Run dataset export

    The splitting of the conglomerated spectra (``pfsCalibrated``,
    ``pfsCoadd``) into individual files dominates the run time, and is
    CPU-bound, so it is done in a pool of ``processes`` worker processes (each
    with its own connection to the butler). The simple transfers (link/copy)
    are done in a pool of threads in this process.

    Parameters
    ----------
    butler : `Butler`
        Data butler.
    base : `str`
        Base directory for output.
    visits : `str`, optional
        Query to apply for visit-based datasets.
    objects : `str`, optional
        Query to apply for object-based datasets.
    mode : `str`, optional
        Mode for copying data, typically "copy" or "link".
    clobber : `bool`, optional
        Clobber file if it already exists?
    processes : `int`, optional
        Number of processes to use. If ``1``, everything is done serially in
        this process.
    """
    # Gather the spectra containers to split, and how to split them
    containers: List[Tuple[DatasetRef, str, str, str, Dict[str, Any], int]] = []
    for spectraDataset in SPLIT_TEMPLATES:
        lsfDataset = spectraDataset + "Lsf"
        for spectraRef in queryRefs(butler, spectraDataset, objects):
            containers.append((
                spectraRef,
                lsfDataset,
                os.path.join(base, SPLIT_TEMPLATES[spectraDataset]),
                os.path.join(base, LSF_TEMPLATES[lsfDataset]),
                getDataId(butler.registry, spectraRef.dataId),
                getSize(butler.getURI(spectraRef)) if processes > 1 else 0,
            ))
    # Start the biggest first, for better load balancing
    containers.sort(key=lambda cc: cc[-1], reverse=True)
    chunking = getChunking([cc[-1] for cc in containers], processes)

    if processes > 1:
        splitter: Executor = ProcessPoolExecutor(
            max_workers=processes,
            mp_context=multiprocessing.get_context("spawn"),  # Butler (sqlalchemy) isn't fork-safe
            initializer=_initWorker,
            initargs=(butler, logging.getLogger().getEffectiveLevel()),
        )
        transferrer: Executor = ThreadPoolExecutor(max_workers=processes)
        splitFunc = _splitWorker
    else:
        splitter = transferrer = _SerialExecutor()
        splitFunc = partial(splitSpectra, butler)

    splits: Dict[Future, str] = {}
    transfers: List[Future] = []
    try:
        for (spectraRef, lsfDataset, spectrumTemplate, lsfTemplate, dataId, _), numChunks in zip(
            containers, chunking
        ):
            for chunk in range(numChunks):
                future = splitter.submit(
                    splitFunc,
                    spectraRef,
                    lsfDataset,
                    spectrumTemplate,
                    lsfTemplate,
                    dataId,
                    clobber,
                    chunk,
                    numChunks,
                )
                name = spectraRef.datasetType.name
                splits[future] = f"{name} {spectraRef.dataId} ({chunk + 1}/{numChunks})"

        # While the worker processes are splitting, we do the simple transfers.
        # The butler operations are done in this thread; only the filesystem
        # operations are done in the threads.
        for dataset in COPY_TEMPLATES:
            template = os.path.join(base, COPY_TEMPLATES[dataset])
            for ref in queryRefs(butler, dataset, visits):
                source, target = planTransfer(butler, ref, template)
                transfers.append(transferrer.submit(transferFile, source, target, mode, clobber))

        for future in transfers:
            future.result()  # Raises if there was a problem
        _LOG.info("Transferred %d datasets", len(transfers))

        numDone = 0
        remaining = set(splits)
        while remaining:
            done, remaining = wait(remaining, return_when="FIRST_COMPLETED")
            for future in done:
                numWritten = future.result()  # Raises if there was a problem
                numDone += 1
                _LOG.info(
                    "Wrote %d spectra from %s [%d/%d]", numWritten, splits[future], numDone, len(splits)
                )
    except BaseException:
        splitter.shutdown(wait=True, cancel_futures=True)
        transferrer.shutdown(wait=True, cancel_futures=True)
        raise
    splitter.shutdown()
    transferrer.shutdown()


def main():
    """Command-line entry point for dataset export"""
    parser = ArgumentParser(description="Export PFS DRP2D products for downstream users")
    parser.add_argument(
        "-i", "--input", required=True, help="Comma-separated names of the input collection(s)"
    )
    parser.add_argument(
        "-b", "--butler-config", required=True, help="Location of the gen3 butler/registry config file"
    )
    parser.add_argument("--visits", help="Data selection expression for visits")
    parser.add_argument("--objects", help="Data selection expression for objects")
    parser.add_argument("-o", "--output", required=True, help="Output directory")
    parser.add_argument(
        "--mode",
        default="link",
        choices=sorted(set(FileResourcePath.transferModes) - {"move"}),
        help="Mode for transferring existing files",
    )
    parser.add_argument("--clobber", default=False, action="store_true", help="Clobber existing files?")
    parser.add_argument(
        "-j", "--processes", type=int, default=1, help="Number of processes to use for splitting spectra"
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format=_LOG_FORMAT)
    butler = Butler(args.butler_config, collections=args.input.split(","))
    run(butler, args.output, args.visits, args.objects, args.mode, args.clobber, args.processes)
