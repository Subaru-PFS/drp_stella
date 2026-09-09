from typing import Dict, Iterable, List, Mapping

import numpy as np
from collections import defaultdict, Counter

from lsst.pex.config import ConfigField, ConfigurableField, ListField, Field
from lsst.pipe.base import Struct

from lsst.pipe.base import PipelineTask, PipelineTaskConfig, PipelineTaskConnections
from lsst.pipe.base.connectionTypes import Output as OutputConnection
from lsst.pipe.base.connectionTypes import Input as InputConnection
from lsst.pipe.base.connectionTypes import PrerequisiteInput as PrerequisiteConnection
from lsst.pipe.base import QuantumContext
from lsst.pipe.base.connections import InputQuantizedConnection, OutputQuantizedConnection

from lsst.geom import SpherePoint, averageSpherePoint, degrees

from pfs.datamodel import Target, Observations, PfsConfig, Identity
from pfs.datamodel.masks import MaskHelper
from pfs.datamodel.pfsConfig import TargetType, FiberStatus
from pfs.datamodel.drp import PfsCoadd
from pfs.drp.stella.datamodel.drp import PfsArm

from .datamodel import PfsObject, PfsSingle
from .applyFluxCal import calibratePfsArm
from .wavelengthSampling import WavelengthSamplingTask
from .FluxTableTask import FluxTableTask
from .utils.sysUtils import getPfsVersions
from .lsf import Lsf, LsfDict
from .combinedLsf import CombinedLsfConfig, makeCombinedLsf
from .modelWeights import ModelWeightsTask, resampleWeights
from .spectraLsf import armFiberLsfs, combinedSpectraLsf
from .combineSpectra import accumulateWeighted, calculateCoaddWeights
from .gen3 import DatasetRefList, zipDatasetRefs
from .inferPersistence1D import H4Persistence1DInputConnectionMixIn

__all__ = ("CoaddSpectraConfig", "CoaddSpectraTask")


class SetWithNaN:
    """A subset of set which includes at most one NaN, despite the fact that NaN != NaN"""

    def __init__(self, iterable):
        """Construct a set from iterable with at most one NaN"""
        self.__set = set()
        sawNaN = False

        for x in iterable:
            if np.isnan(x):
                if not sawNaN:
                    self.__set.add(x)
                    sawNaN = True
            else:
                self.add(x)

    def add(self, val):
        if np.isnan(val) and np.isnan(list(self)).any():
            return

        self.__set.add(val)

    def __len__(self):
        return self.__set.__len__()

    def __repr__(self):
        return self.__set.__repr__()

    def pop(self):
        return self.__set.pop()


class CoaddSpectraConnections(
    H4Persistence1DInputConnectionMixIn,
    PipelineTaskConnections,
    dimensions=("instrument", "combination", "cat_id", "obj_group"),
):
    """Connections for CoaddSpectraTask"""

    pfsConfig = PrerequisiteConnection(
        name="pfsConfig",
        doc="Top-end fiber configuration",
        storageClass="PfsConfig",
        dimensions=("instrument", "visit"),
        multiple=True,
    )
    objectGroupMap = PrerequisiteConnection(
        name="objectGroupMap",
        doc="Object group map",
        storageClass="ObjectGroupMap",
        dimensions=("instrument", "combination", "cat_id"),
    )
    pfsArm = InputConnection(
        name="pfsArm",
        doc="Extracted spectra",
        storageClass="PfsArm",
        dimensions=("instrument", "visit", "arm", "spectrograph"),
        multiple=True,
    )
    pfsArmLsf = InputConnection(
        name="pfsArmLsf",
        doc="1d line-spread function for extracted spectra",
        storageClass="LsfDict",
        dimensions=("instrument", "visit", "arm", "spectrograph"),
        multiple=True,
    )
    h4Persistence1D = InputConnection(
        name="h4Persistence1D",
        doc="H4RG detector persistence",
        storageClass="H4Persistence1D",
        dimensions=("instrument", "visit", "arm", "spectrograph"),
        multiple=True,
        minimum=0,  # n-arm may be absent.
    )
    sky1d = InputConnection(
        name="sky1d",
        doc="1d sky model",
        storageClass="FocalPlaneFunction",
        dimensions=("instrument", "visit", "arm", "spectrograph"),
        multiple=True,
    )
    fluxCal = InputConnection(
        name="fluxCal",
        doc="Flux calibration model",
        storageClass="FocalPlaneFunction",
        dimensions=("instrument", "visit"),
        multiple=True,
    )

    pfsCoadd = OutputConnection(
        name="pfsCoadd",
        doc="Flux-calibrated coadded object spectra",
        storageClass="PfsObjectSpectra",  # Deprecated in favor of PfsCoadd
        dimensions=("instrument", "combination", "cat_id", "obj_group"),
    )
    pfsCoaddLsf = OutputConnection(
        name="pfsCoaddLsf",
        doc="Line-spread function for pfsCoadd",
        storageClass="LsfDict",
        dimensions=("instrument", "combination", "cat_id", "obj_group"),
    )


class CoaddSpectraConfig(PipelineTaskConfig, pipelineConnections=CoaddSpectraConnections):
    """Configuration for CoaddSpectraTask"""
    wavelength = ConfigurableField(target=WavelengthSamplingTask, doc="Wavelength sampling")
    resampleOrder = Field(dtype=int, default=1, doc="Interpolation order; >=1 uses a Lanczos of that order")
    resampleMinWeight = Field(dtype=float, default=0.5, doc="Minimum weight for interpolation")
    lsf = ConfigField(dtype=CombinedLsfConfig, doc="Construction of the coadded line-spread function")
    mask = ListField(dtype=str, default=["NO_DATA", "SUSPECT", "BAD_SKY", "BAD_FLUXCAL", "BAD_FIBERNORMS"],
                     doc="Mask values to reject when combining")
    fluxTable = ConfigurableField(target=FluxTableTask, doc="Flux table")
    objId = ListField(dtype=int, default=[], doc="Object IDs to process; empty for all")
    doModelWeights = Field(
        dtype=bool,
        default=True,
        doc=(
            "Weight by the inverse of a model variance? Otherwise, weight by the inverse of the measured "
            "variance, which biases the coadd low because the measured variance is correlated with the noise."
        ),
    )
    modelWeights = ConfigurableField(target=ModelWeightsTask, doc="Model inverse-variance weights")
    doSubtractPersistence = Field(dtype=bool, default=True, doc="Subtract persistent electrons?")


class CoaddSpectraTask(PipelineTask):
    """Coadd multiple observations"""
    _DefaultName = "coaddSpectra"
    ConfigClass = CoaddSpectraConfig

    fluxTable: FluxTableTask
    modelWeights: ModelWeightsTask

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.makeSubtask("wavelength")
        self.makeSubtask("fluxTable")
        self.makeSubtask("modelWeights")

    def run(self, data: Mapping[Identity, Struct]) -> Struct:
        """Coadd multiple observations

        data : `dict` mapping `Identity` to `Struct`
            Input data. Each element contains data for a single spectrograph
            arm, with attributes:
            - ``identity`` (`Identity`): identity of the data.
            - ``pfsArm`` (`PfsArm`): extracted spectra from spectrograph arm.
            - ``pfsArmLsf`` (`LsfDict`): line-spread function for ``pfsArm``.
            - ``h4Persistence1D`` (`H4Persistence1D`): H4RG persistence.
                ``h4Persistence1D`` key exists only for ``n`` arm.
            - ``sky1d`` (`FocalPlaneFunction`): 1d sky subtraction model.
            - ``fluxCal`` (`FocalPlaneFunction`): flux calibration solution.
            - ``pfsConfig`` (`PfsConfig`): PFS fiber configuration.

        Returns
        -------
        pfsCoadd : `PfsCoadd`
            Coadded spectra, indexed by target.
        pfsCoaddLsf : `LsfDict`
            Line-spread functions for coadded spectra, indexed by target.
        """
        if self.config.doSubtractPersistence:
            for identity, dd in data.items():
                if identity.arm == "n":
                    dd.pfsArm.flux -= dd.h4Persistence1D.select(dd.pfsArm.fiberId).flux
                    self.log.info("Persistence was subtracted: %s", identity)

        targetTypes = (TargetType.SCIENCE, TargetType.FLUXSTD, TargetType.SKY)
        targetSources = defaultdict(list)
        for identity, dd in data.items():
            for target in dd.pfsConfig.select(fiberStatus=FiberStatus.GOOD, targetType=targetTypes):
                targetSources[target].append(identity)

        # The LSF of each fibre of each input: once per input, so that each detector's LSF appears once
        for dd in data.values():
            dd.fiberLsfs = armFiberLsfs(dd.pfsArm, dd.pfsArmLsf)

        pfsCoadd: Dict[Target, PfsObject] = {}
        pfsCoaddLsf: Dict[Target, Lsf] = {}
        for target, sources in targetSources.items():
            result = self.process(target, {identity: data[identity] for identity in sources})
            pfsCoadd[target] = result.pfsObject
            pfsCoaddLsf[target] = result.pfsObjectLsf

        # The LSF written with the spectra is keyed by each spectrum's target (as in the PfsCoadd)
        lsf = combinedSpectraLsf({pfsCoadd[tt].target: ll for tt, ll in pfsCoaddLsf.items()},
                                 {ss.target: ss.wavelength for ss in pfsCoadd.values()})
        return Struct(
            pfsCoadd=PfsCoadd(pfsCoadd.values(), getPfsVersions(), lsf=lsf),
            pfsCoaddLsf=LsfDict(pfsCoaddLsf),
        )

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
        assert butler.quantum.dataId is not None
        ogm = butler.get(inputRefs.objectGroupMap)
        catId = butler.quantum.dataId["cat_id"]
        objGroup = butler.quantum.dataId["obj_group"]
        objId = ogm.objId[ogm.objGroup == objGroup]
        if self.config.objId:
            objId = np.intersect1d(objId, np.array(self.config.objId, dtype=int))

        if len(objId) == 0:
            self.log.warn("No objects to process for cat_id=%d, obj_group=%d", catId, objGroup)
            return
        self.log.info("Processing %d objects for cat_id=%d, obj_group=%d", len(objId), catId, objGroup)

        persistenceRefs = {
            ref.dataId: ref
            for ref in getattr(inputRefs, "h4Persistence1D", [])
        }

        data: Dict[Identity, Struct] = {}
        for pfsConfigRef, pfsArmRef, pfsArmLsfRef, sky1dRef, fluxCalRef in zipDatasetRefs(
            DatasetRefList.fromList(inputRefs.pfsConfig),
            DatasetRefList.fromList(inputRefs.pfsArm),
            DatasetRefList.fromList(inputRefs.pfsArmLsf),
            DatasetRefList.fromList(inputRefs.sky1d),
            DatasetRefList.fromList(inputRefs.fluxCal),
        ):
            pfsConfig: PfsConfig = butler.get(pfsConfigRef)
            pfsArm: PfsArm = butler.get(pfsArmRef).select(pfsConfig, catId=catId, objId=objId)
            if len(pfsArm) == 0:
                continue
            identity = pfsArm.identity
            data[identity] = Struct(
                identity=identity,
                pfsArm=pfsArm,
                pfsArmLsf=butler.get(pfsArmLsfRef),
                sky1d=butler.get(sky1dRef),
                fluxCal=butler.get(fluxCalRef),
                pfsConfig=pfsConfig.select(fiberId=pfsArm.fiberId),
            )
            if self.config.doSubtractPersistence and identity.arm == "n":
                data[identity].h4Persistence1D = butler.get(
                    persistenceRefs[pfsArmRef.dataId]
                )

        outputs = self.run(data)
        butler.put(outputs, outputRefs)

    def getTarget(self, target: Target, pfsConfigList: List[PfsConfig]) -> Target:
        """Generate a fully-populated `Target` for this target

        We combine the various declarations about the target in the
        ``PfsConfig``s, ensuring the output `Target` has everything it needs
        (e.g., ``targetType``, ``fiberFlux``).

        Parameters
        ----------
        target : `Target`
            Basic identity of target (including ``catId`` and ``objId``).
        pfsConfigList : iterable of `PfsConfig`
            List of top-end configurations. This should include only the target
            of interest.

        Returns
        -------
        result : `Target`
            Fully-populated ``Target``.
        """
        if any(len(cfg) != 1 for cfg in pfsConfigList):
            raise RuntimeError("Multiple fibers included in pfsConfig")
        radec = averageSpherePoint([SpherePoint(cfg.ra[0]*degrees, cfg.dec[0]*degrees) for
                                    cfg in pfsConfigList])

        targetType = Counter([cfg.targetType[0] for cfg in pfsConfigList])
        if len(targetType) > 1:
            self.log.warn("Multiple targetType for target %s (%s); using most common" % (target, targetType))
        targetType = targetType.most_common(1)[0][0]

        fiberFlux = defaultdict(list)
        for pfsConfig in pfsConfigList:
            for ff, flux in zip(pfsConfig.filterNames[0], pfsConfig.fiberFlux[0]):
                fiberFlux[ff].append(flux)
        for ff in fiberFlux:
            flux = SetWithNaN(fiberFlux[ff])
            if len(flux) > 1:
                self.log.warn("Multiple %s flux for target %s (%s); using average" % (ff, target, flux))
                flux = np.average(np.array(fiberFlux[ff]))
            else:
                flux = flux.pop()
            fiberFlux[ff] = flux

        return Target(target.catId, target.tract, target.patch, target.objId,
                      radec.getRa().asDegrees(), radec.getDec().asDegrees(),
                      targetType, dict(**fiberFlux))

    def getObservations(self, dataIdList: Iterable[Identity], pfsConfigList: Iterable[PfsConfig]
                        ) -> Observations:
        """Construct a list of observations of the target

        Parameters
        ----------
        dataIdList : iterable of `Identity`
            List of structs that identify the observation, containing ``visit``,
            ``arm`` and ``spectrograph``.
        pfsConfigList : iterable of `pfs.datamodel.PfsConfig`
            List of top-end configurations. This should include only the target
            of interest.

        Returns
        -------
        observations : `Observations`
            Observations of the target.
        """
        if any(len(cfg) != 1 for cfg in pfsConfigList):
            raise RuntimeError("Multiple fibers included in pfsConfig")
        visit = np.array([dataId.visit for dataId in dataIdList])
        arm = [dataId.arm for dataId in dataIdList]
        spectrograph = np.array([dataId.spectrograph for dataId in dataIdList])
        pfsDesignId = np.array([pfsConfig.pfsDesignId for pfsConfig in pfsConfigList])
        fiberId = np.array([pfsConfig.fiberId[0] for pfsConfig in pfsConfigList])
        pfiNominal = np.array([pfsConfig.pfiNominal[0] for pfsConfig in pfsConfigList])
        pfiCenter = np.array([pfsConfig.pfiCenter[0] for pfsConfig in pfsConfigList])
        obsTime = [dataId.obsTime for dataId in dataIdList]
        expTime = np.array([dataId.expTime for dataId in dataIdList])
        return Observations(
            visit, arm, spectrograph, pfsDesignId, fiberId, pfiNominal, pfiCenter, obsTime, expTime
        )

    def calibrate(self, spectrum: PfsArm, data: Struct) -> Struct:
        """Calibrate the spectrum of a single target

        Parameters
        ----------
        spectrum : `PfsArm`
            Spectrum of the target (a single fiber), in units of counts. This
            will be modified.
        data : `Struct`
            Data for the pfsArm containing the target.

        Returns
        -------
        spectrum : `PfsSingle`
            Calibrated spectrum of the target.
        weights : `numpy.ndarray` of `float`, or `None`
            Inverse-variance weights for the calibrated spectrum, from a model
            of the variance (see ``ModelWeightsTask``), or `None` if
            ``doModelWeights`` is disabled.
        """
        norm = spectrum.norm.copy()
        spectrum = calibratePfsArm(spectrum, data.pfsConfig, data.sky1d, data.fluxCal)
        # calibratePfsArm divides by the norm and the flux calibration (the dispersion cancels)
        cal = data.fluxCal(spectrum.wavelength, data.pfsConfig.select(fiberId=spectrum.fiberId))
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = 1.0/(norm*np.asarray(cal.values))
        single = spectrum.extractFiber(PfsSingle, data.pfsConfig, spectrum.fiberId[0])
        # Model the variance at the original sampling, where the pixels are independent. The throughput
        # falls steeply near the dichroics, so we model the variance in units of counts.
        weights = self.modelWeights.run(single, scale[0]) if self.config.doModelWeights else None
        return Struct(spectrum=single, weights=weights)

    def getSpectrum(self, target: Target, data: Struct) -> Struct:
        """Return a calibrated spectrum for the nominated target

        Parameters
        ----------
        target : `Target`
            Target of interest.
        data : `Struct`
            Data for a pfsArm containing the object of interest.

        Returns
        -------
        spectrum : `PfsSingle`
            Calibrated spectrum of the target.
        weights : `numpy.ndarray` of `float`, or `None`
            Inverse-variance weights for the calibrated spectrum, or `None` to
            use the measured variance.
        """
        spectrum = data.pfsArm.select(data.pfsConfig, catId=target.catId, objId=target.objId)
        return self.calibrate(spectrum, data)

    def process(self, target: Target, data: Dict[Identity, Struct]) -> Struct:
        """Generate coadded spectra for a single target

        Parameters
        ----------
        target : `Target`
            Target for which to generate coadded spectra.
        data : `dict` mapping `Identity` to `Struct`
            Data from which to generate coadded spectra. These are the results
            from the ``readData`` method.

        Returns
        -------
        pfsObject : `PfsObject`
            Coadded spectrum.
        pfsObjectLsf : `Lsf`
            Line-spread function for coadded spectrum.
        """
        pfsConfigList = [dd.pfsConfig.select(catId=target.catId, objId=target.objId) for dd in data.values()]
        target = self.getTarget(target, pfsConfigList)
        observations = self.getObservations(data.keys(), pfsConfigList)
        wavelength = self.wavelength.run(any(ident.arm == "m" for ident in data))

        calibrated = [self.getSpectrum(target, dd) for dd in data.values()]
        spectra = [cc.spectrum for cc in calibrated]
        lsfList = [getattr(dd, "fiberLsfs", dd.pfsArmLsf) for dd in data.values()]
        flags = MaskHelper.fromMerge([ss.flags for ss in spectra])
        combination = self.combine(spectra, lsfList, flags, wavelength, [cc.weights for cc in calibrated])
        fluxTable = self.fluxTable.run([dd.getDict() for dd in data.keys()], spectra)

        coadd = PfsObject(target, observations, combination.wavelength, combination.flux,
                          combination.mask, combination.sky, combination.covar, combination.covar2, flags,
                          getPfsVersions(), fluxTable)
        return Struct(pfsObject=coadd, pfsObjectLsf=combination.lsf)

    def combine(self, spectraList, lsfList, flags, wavelength: np.ndarray, weightsList=None):
        """Combine spectra

        Parameters
        ----------
        spectraList : iterable of `pfs.datamodel.PfsFiberArray`
            List of spectra to combine for each visit.
        lsfList : iterable of `pfs.drp.stella.LsfDict`, or `None`
            Line-spread functions (indexed by fiberId) for each spectrum, or
            `None` to skip the line-spread function of the combination.
        flags : `pfs.datamodel.MaskHelper`
            Mask interpreter, for identifying bad pixels.
        wavelength : `np.ndarray`
            Wavelength array for the combined spectrum.
        weightsList : iterable of (`numpy.ndarray` of `float` or `None`), optional
            Inverse-variance weights for each spectrum, at the original
            sampling (see ``ModelWeightsTask``). These are resampled along with
            the spectra. If `None` (for all spectra, or for an individual
            spectrum), we weight by the inverse of the measured variance.

        Returns
        -------
        flux : `numpy.ndarray` of `float`
            Flux measurements for combined spectrum.
        sky : `numpy.ndarray` of `float`
            Sky measurements for combined spectrum.
        covar : `numpy.ndarray` of `float`
            Covariance matrix for combined spectrum.
        mask : `numpy.ndarray` of `int`
            Mask for combined spectrum.
        lsf : `pfs.drp.stella.CombinedLsf` or `None`
            Line-spread function for combined spectrum (`None` if
            ``lsfList`` is `None`).
        """
        # First, resample to a common wavelength sampling
        resampled = []
        resampledWeights = []
        numCovar = self.config.resampleOrder + 1  # Expected number of covariance diagonals
        if weightsList is None:
            weightsList = [None]*len(spectraList)
        resampleKwargs = dict(
            order=self.config.resampleOrder,
            minWeight=self.config.resampleMinWeight,
            bad=self.config.mask,
        )
        for spectrum, weights in zip(spectraList, weightsList, strict=True):
            resampled.append(spectrum.resample(wavelength, **resampleKwargs))
            resampledWeights.append(
                None if weights is None else resampleWeights(spectrum, weights, wavelength, **resampleKwargs)
            )
        assert all(rr.covar.shape[0] == numCovar for rr in resampled)

        # Now do a weighted coaddition
        archetype = resampled[0]
        length = archetype.length
        mask = np.zeros(length, dtype=archetype.mask.dtype)
        flux = np.zeros(length, dtype=archetype.flux.dtype)
        sky = np.zeros(length, dtype=archetype.sky.dtype)
        covar = np.zeros((numCovar, length), dtype=archetype.covar.dtype)

        weights = calculateCoaddWeights(resampled, self.config.mask, resampledWeights)
        sumWeights = weights.sumWeights
        accumulateWeighted([ss.flux for ss in resampled], weights.weights, weights.selects, flux)
        accumulateWeighted([ss.sky for ss in resampled], weights.weights, weights.selects, sky)
        accumulateWeighted([ss.covar for ss in resampled], [ww**2 for ww in weights.weights], weights.selects,
                           covar)
        for ss, select in zip(resampled, weights.selects):
            mask[select] |= ss.mask[select]

        good = sumWeights > 0
        ww = sumWeights[good]
        flux[good] /= ww
        sky[good] /= ww
        covar[:, good] /= ww**2
        covar[:, ~good] = np.inf
        mask[~good] = flags["NO_DATA"]
        covar2 = np.zeros((1, 1), dtype=archetype.covar.dtype)
        lsf = None
        if lsfList is not None:
            lsf = makeCombinedLsf(
                [ll.get(ss.observations.fiberId[0]) for ll, ss in zip(lsfList, spectraList)],
                [ss.wavelength for ss in spectraList],
                wavelength,
                weights.weights,
                weights.selects,
                self.config.resampleOrder,
                self.config.lsf,
            )
        return Struct(wavelength=archetype.wavelength, flux=flux, sky=sky, covar=covar,
                      mask=mask, covar2=covar2, lsf=lsf)
