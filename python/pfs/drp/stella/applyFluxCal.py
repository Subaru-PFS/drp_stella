from collections import defaultdict

import numpy as np
from numpy.typing import ArrayLike

from lsst.pipe.base import (
    PipelineTask,
    PipelineTaskConfig,
    PipelineTaskConnections,
    QuantumContext,
    Struct,
)
from lsst.pipe.base.connections import InputQuantizedConnection, OutputQuantizedConnection
from lsst.pipe.base.connectionTypes import Output as OutputConnection
from lsst.pipe.base.connectionTypes import Input as InputConnection
from lsst.pipe.base.connectionTypes import PrerequisiteInput as PrerequisiteConnection

from lsst.pex.config import ConfigurableField

from pfs.datamodel import FiberStatus, PfsConfig, PfsFiberNorms, Target, TargetType
from pfs.datamodel.drp import PfsCalibrated

from .barycentricCorrection import applyBarycentricCorrection
from .datamodel import PfsArm, PfsFiberArray, PfsFiberArraySet, PfsMerged, PfsSingle
from .focalPlaneFunction import FluxCalib, FocalPlaneFunction
from .gen3 import readDatasetRefs
from .interpolate import calculateDispersion
from .lsf import LsfDict
from .spectraLsf import combinedSpectraLsf, selectSpectraLsf
from .subtractSky1d import subtractSky1d
from .utils.sysUtils import getPfsVersions
from .FluxTableTask import FluxTableTask

from collections.abc import Iterable

__all__ = ("applyFiberNorms", "calibratePfsArm", "fluxCalibrate", "ApplyFluxCalConfig", "ApplyFluxCalTask")


def applyFiberNorms(
    pfsArm: PfsArm,
    fiberNorms: PfsFiberNorms,
    doCheckHashes: bool = True,
) -> set[int]:
    """Apply fiber normalisation to a PfsArm

    Parameters
    ----------
    pfsArm : `PfsArm`
        Arm spectra to which to apply normalisation.
    fiberNorms : `PfsFiberNorms`
        Fiber normalisations.
    doCheckHashes : `bool`, optional
        Check hashes for consistency?

    Returns
    -------
    missingFiberId : `set` of `int`
        FiberIds for which we don't have a normalisation.
    """
    if doCheckHashes:
        spectrograph = pfsArm.identity.spectrograph
        if spectrograph in fiberNorms.fiberProfilesHash:
            expectHash = fiberNorms.fiberProfilesHash[spectrograph]
            gotHash = pfsArm.metadata["PFS.HASH.FIBERPROFILES"]
            if gotHash != expectHash:
                raise RuntimeError(f"Hash mismatch for fiberProfiles: {gotHash} != {expectHash}")

    badFiberNorms = pfsArm.flags.add("BAD_FIBERNORMS")

    # Catch fibers without a fiberNorms entry.
    # N.b. we must modify pfsArm in place, so we can't use pfsArm.select (which returns a copy)
    rowOfFiberId = {fiberId: row for row, fiberId in enumerate(fiberNorms.fiberId)}
    have = np.array([fiberId in rowOfFiberId for fiberId in pfsArm.fiberId], dtype=bool)
    missingFiberId = set(pfsArm.fiberId[~have].tolist())
    pfsArm.mask[~have] |= badFiberNorms

    # Apply the fiberNorms
    index = np.where(have)[0]
    values = fiberNorms.values[[rowOfFiberId[fiberId] for fiberId in pfsArm.fiberId[index]]]  # a copy
    bad = (values == 0.0) | ~np.isfinite(values)
    if np.any(bad):
        values[bad] = 1.0
        pfsArm.mask[index] |= np.where(bad, badFiberNorms, 0).astype(pfsArm.mask.dtype)
    pfsArm.norm[index] *= values

    return missingFiberId


def fluxCalibrate(
    spectra: PfsFiberArray | PfsFiberArraySet,
    pfsConfig: PfsConfig,
    fluxCal: FocalPlaneFunction,
    useFluxCalVariance: bool = False,
) -> None:
    """Apply flux calibration to spectra

    Parameters
    ----------
    spectra : subclass of `PfsFiberArray` or `PfsFiberArraySet`
        Spectra (or spectrum) to flux-calibrate.
    pfsConfig : `PfsConfig`
        Top-end configuration.
    fluxCal : subclass of `FocalPlaneFunction`
        Flux calibration model.
    useFluxCalVariance : `bool`, optional
        Include the variance in the fluxCal when computing the output variance?
        This term can dwarf the other variance contributions, leading to
        erroneous conclusions about the noise in the calibrated spectra.
    """
    cal = fluxCal(spectra.wavelength, pfsConfig.select(fiberId=spectra.fiberId))
    with np.errstate(divide="ignore", invalid="ignore"):
        spectra /= spectra.norm
        spectra /= cal.values  # includes spectrum.variance /= cal.values**2
        if useFluxCalVariance:
            spectra.variance[:] += cal.variances * spectra.flux**2 / cal.values**2
    spectra.norm[:] = 1.0  # We've deliberately changed the normalisation
    bad = np.array(cal.masks) | (np.array(cal.values) == 0.0)
    bad |= ~np.isfinite(cal.values) | ~np.isfinite(cal.variances)
    spectra.mask[bad] |= spectra.flags.add("BAD_FLUXCAL")


def calibratePfsArm(
    spectra: PfsArm,
    pfsConfig: PfsConfig,
    sky1d: FocalPlaneFunction,
    fluxCal: FocalPlaneFunction,
    fiberNorms: PfsFiberNorms | None = None,
    doCheckFiberNormsHashes: bool = True,
    wavelength: ArrayLike | None = None,
) -> PfsArm:
    """Calibrate a PfsArm

    Parameters
    ----------
    spectra : `PfsArm`
        PfsArm spectra, modified.
    sky1d : `FocalPlaneFunction`
        1d sky model.
    fluxCal : `FocalPlaneFunction`
        Flux calibration model.
    fiberNorms : `PfsFiberNorms`, optional
        Fiber normalisations.
    doCheckFiberNormsHashes : `bool`, optional
        Check hashes in the fiberNorms for consistency?
    wavelength : `numpy.ndarray` of `float`, optional
        Wavelength array for optional resampling.

    Returns
    -------
    spectra : `PfsArm`
        Calibrated PfsArm spectra.
    """
    pfsConfig = pfsConfig.select(fiberId=spectra.fiberId)
    spectra /= calculateDispersion(spectra.wavelength)  # Convert to electrons/nm
    if fiberNorms is not None:
        applyFiberNorms(spectra, fiberNorms, doCheckFiberNormsHashes)
    subtractSky1d(spectra, pfsConfig, sky1d)
    applyBarycentricCorrection(spectra)
    fluxCalibrate(spectra, pfsConfig, fluxCal)
    if wavelength is not None:
        spectra = spectra.resample(wavelength)  # sampling of pfsArm related to the flux values
    return spectra


class ApplyFluxCalConnections(PipelineTaskConnections, dimensions=("instrument", "visit")):
    """Connections for ApplyFluxCalTask"""

    fluxCal = InputConnection(
        name="fluxCal",
        doc="Flux calibration model",
        storageClass="FocalPlaneFunction",
        dimensions=("instrument", "visit"),
    )
    pfsMerged = InputConnection(
        name="pfsMerged",
        doc="Merged spectra from exposure",
        storageClass="PfsMerged",
        dimensions=("instrument", "visit"),
    )
    pfsMergedLsf = PrerequisiteConnection(
        name="pfsMergedLsf",
        doc="Deprecated pickled line-spread function of merged spectra, used only if the pfsMerged has none",
        storageClass="LsfDict",
        dimensions=("instrument", "visit"),
        minimum=0,
    )
    pfsConfig = PrerequisiteConnection(
        name="pfsConfig",
        doc="Top-end fiber configuration",
        storageClass="PfsConfig",
        dimensions=("instrument", "visit"),
    )
    pfsArm = InputConnection(
        name="pfsArm",
        doc="Extracted spectra",
        storageClass="PfsArm",
        dimensions=("instrument", "visit", "arm", "spectrograph"),
        multiple=True,
    )
    sky1d = InputConnection(
        name="sky1d",
        doc="1d sky model",
        storageClass="FocalPlaneFunction",
        dimensions=("instrument", "visit", "arm", "spectrograph"),
        multiple=True,
    )
    pfsCalibrated = OutputConnection(
        name="pfsCalibrated",
        doc="Flux-calibrated object spectrum",
        storageClass="PfsCalibrated",
        dimensions=("instrument", "visit"),
    )


class ApplyFluxCalConfig(PipelineTaskConfig, pipelineConnections=ApplyFluxCalConnections):
    """Configuration for ApplyFluxCalTask"""

    fluxTable = ConfigurableField(target=FluxTableTask, doc="Flux table")


class ApplyFluxCalTask(PipelineTask):
    """Apply the flux calibration"""

    ConfigClass = ApplyFluxCalConfig
    _DefaultName = "applyFluxCal"

    fluxTable: FluxTableTask

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.makeSubtask("fluxTable")

    def run(
        self,
        fluxCal: FluxCalib,
        pfsMerged: PfsMerged,
        pfsConfig: PfsConfig,
        pfsArmList: list[PfsArm],
        sky1dList: Iterable[FluxCalib],
        pfsMergedLsf: LsfDict | None = None,
    ) -> Struct:
        """Measure and apply the flux calibration

        Parameters
        ----------
        fluxCal : `FluxCalib`
            Flux calibration solution.
        pfsMerged : `PfsMerged`
            Merged spectra, containing observations of ``FLUXSTD`` sources.
        pfsConfig : `PfsConfig`
            PFS fiber configuration.
        pfsArmList : iterable of `PfsArm`
            List of extracted spectra, for constructing the flux table.
        sky1dList : iterable of `FluxCalib`
            Corresponding list of 1d sky subtraction models.
        pfsMergedLsf : `LsfDict`, optional
            The deprecated pickled LSF of the merged spectra, used only if
            ``pfsMerged`` has no ``lsf`` (it was written before it existed).

        Returns
        -------
        pfsCalibrated : `PfsCalibrated`
            Calibrated spectra, with their ``lsf``: that of the merged spectra,
            by target (the flux calibration is smooth, so doesn't change it).
        """
        fluxCalibrate(pfsMerged, pfsConfig, fluxCal)

        calibrated = []
        fiberToArm = defaultdict(list)
        for ii, (pfsArm, sky1d) in enumerate(zip(pfsArmList, sky1dList)):
            calibratePfsArm(pfsArm, pfsConfig, sky1d, fluxCal)
            for ff in pfsArm.fiberId:
                fiberToArm[ff].append(ii)
            calibrated.append(pfsArm)

        selection = pfsConfig.getSelection(fiberStatus=FiberStatus.GOOD)
        selection &= ~pfsConfig.getSelection(targetType=TargetType.ENGINEERING)
        fiberId = pfsMerged.fiberId[np.isin(pfsMerged.fiberId, pfsConfig.fiberId[selection])]

        pfsCalibrated: dict[Target, PfsSingle] = {}
        fiberIdByTarget: dict[Target, int] = {}
        for ff in fiberId:
            extracted = pfsMerged.extractFiber(PfsSingle, pfsConfig, ff)
            extracted.fluxTable = self.fluxTable.run(
                [calibrated[ii].identity.getDict() for ii in fiberToArm[ff]],
                [pfsArmList[ii].extractFiber(PfsSingle, pfsConfig, ff) for ii in fiberToArm[ff]],
            )
            extracted.metadata = getPfsVersions()

            target = extracted.target
            pfsCalibrated[target] = extracted
            fiberIdByTarget[target] = int(ff)

        wavelength = {target: spectrum.wavelength for target, spectrum in pfsCalibrated.items()}
        if pfsMerged.lsf is not None:
            lsf = selectSpectraLsf(pfsMerged.lsf, fiberIdByTarget, wavelength)
        elif pfsMergedLsf is not None:
            lsf = combinedSpectraLsf({tt: pfsMergedLsf[ff] for tt, ff in fiberIdByTarget.items()}, wavelength)
        else:
            self.log.warning("The pfsMerged has no LSF, and no pickled pfsMergedLsf was found: "
                             "the pfsCalibrated will have none")
            lsf = None
        return Struct(pfsCalibrated=PfsCalibrated(pfsCalibrated.values(), getPfsVersions(), lsf=lsf))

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
        armInputs = readDatasetRefs(butler, inputRefs, "pfsArm", "sky1d")
        inputs = butler.get(inputRefs)
        for name in ("pfsArm", "sky1d"):
            inputs.pop(name, None)

        outputs = self.run(**inputs, pfsArmList=armInputs.pfsArm, sky1dList=armInputs.sky1d)
        butler.put(outputs, outputRefs)
