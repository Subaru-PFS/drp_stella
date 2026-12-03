import numpy as np
from lsst.utils import continueClass
import lsst.afw.image
import pfs.datamodel.pfsDetectorMap

from .DetectorMapContinued import DetectorMap
from .Distortion import Distortion
from .LayeredDetectorMapContinued import LayeredDetectorMap
from .math import makeAffineTransform, getAffineParameters
from .OpticalModel import SlitModel, OpticsModel, DetectorModel
from .OpticalModelDetectorMap import OpticalModelDetectorMap
from .SplinedDetectorMapContinued import SplinedDetectorMap
from .utils.sysUtils import headerToMetadata

__all__ = ("OpticalModelDetectorMap",)


@continueClass  # noqa: F811 (redefinition)
class OpticalModelDetectorMap:  # noqa: F811 (redefinition)
    @classmethod
    def fromDetectorMap(cls, detectorMap: DetectorMap) -> "OpticalModelDetectorMap":
        """Construct from another DetectorMap

        Instances of different DetectorMap subclasses are upgraded/converted
        to `OpticalModelDetectorMap`.

        Parameters
        ----------
        detectorMap : `pfs.drp.stella.DetectorMap`
            DetectorMap to convert.

        Returns
        -------
        self : `OpticalModelDetectorMap`
            OpticalModelDetectorMap representation of the input.
        """
        if isinstance(detectorMap, OpticalModelDetectorMap):
            # Nothing to do
            return detectorMap.clone()

        bbox = detectorMap.bbox
        visitInfo = detectorMap.visitInfo
        metadata = detectorMap.metadata

        if isinstance(detectorMap, SplinedDetectorMap):
            spatialOffsets = detectorMap.getSpatialOffsets()
            spectralOffsets = detectorMap.getSpectralOffsets()
            if not np.all(spatialOffsets == 0.0) or not np.all(spectralOffsets == 0.0):
                raise RuntimeError("Cannot convert a SplinedDetectorMap with non-zero slit offsets")
            slit = SlitModel(detectorMap)
            optics = OpticsModel(detectorMap)
            detector = DetectorModel(bbox)
            return cls(slit, optics, detector, visitInfo, metadata)

        if isinstance(detectorMap, LayeredDetectorMap):
            slit = SlitModel(detectorMap.base)
            optics = OpticsModel(detectorMap.base, detectorMap.distortions)
            if detectorMap.getDividedDetector():
                detector = DetectorModel(bbox, detectorMap.getRightCcd())
            else:
                detector = DetectorModel(bbox)
            new = cls(slit, optics, detector, visitInfo, metadata)
            # The LayeredDetectorMap applies the slit offsets using the signed fiberPitch and
            # wavelengthDispersion of the base, but the SlitModel uses their absolute values (so the
            # offsets need to be negated if the scale is negative).
            base = detectorMap.base
            row = bbox.getCenterY()
            fiberPitch = np.median(np.diff(base.getXCenter(base.fiberId, np.full(len(base), row))))
            middleFiberId = base.fiberId[len(base) // 2]
            dispersion = base.findWavelength(middleFiberId, row + 1) - base.findWavelength(middleFiberId, row)
            spatialOffsets = detectorMap.getSpatialOffsets() * np.sign(fiberPitch)
            spectralOffsets = detectorMap.getSpectralOffsets() * np.sign(dispersion)
            new.setSlitOffsets(spatialOffsets, spectralOffsets)
            return new

        raise RuntimeError(f"Unsupported DetectorMap type: {type(detectorMap)}")

    @classmethod
    def fromDatamodel(cls, detMap):
        """Construct from the pfs.datamodel representation

        Parameters
        ----------
        detMap : `pfs.datamodel.OpticalModelDetectorMap`
            datamodel representation of OpticalModelDetectorMap.

        Returns
        -------
        self : `pfs.drp.stella.OpticalModelDetectorMap`
            drp_stella representation of OpticalModelDetectorMap.
        """
        if not isinstance(detMap, pfs.datamodel.OpticalModelDetectorMap):
            raise RuntimeError(f"Wrong type: {detMap}")

        # Before PIPE2D-1823, the fiberPitch could be negative, and this leads to worse distortion fits
        # because the normalized range is outside the expected bounds. If the fiberPitch is negative and
        # there's a distortion, it was fit using the negative fiberPitch, so we'll leave it alone.
        # But if there's no distortion, we can fix it without causing any problems, so long as we also
        # change the sign of the spatial offsets (which are divided by the fiberPitch).
        fiberPitch = detMap.fiberPitch
        spatialOffsets = detMap.spatialOffsets.astype(np.float64)
        if fiberPitch < 0 and not detMap.slitDistortions:
            fiberPitch = abs(fiberPitch)
            spatialOffsets = -spatialOffsets

        slit = SlitModel(
            detMap.fiberId.astype(np.int32),
            fiberPitch, detMap.fiberMin, detMap.wavelengthDispersion, detMap.wavelengthMin,
            spatialOffsets, detMap.spectralOffsets.astype(np.float64),
            [Distortion.fromDatamodel(dd) for dd in detMap.slitDistortions],
        )

        optics = OpticsModel(
            detMap.spatialOptics.astype(np.float64), detMap.spectralOptics.astype(np.float64),
            detMap.xOptics.astype(np.float64), detMap.yOptics.astype(np.float64),
            [Distortion.fromDatamodel(dd) for dd in detMap.opticsDistortions],
        )
        detectorDistortions = [Distortion.fromDatamodel(dd) for dd in detMap.detectorDistortions]
        if detMap.dividedDetector:
            detector = DetectorModel(
                detMap.box.toLsst(),
                makeAffineTransform(detMap.rightCcd.astype(np.float64)),
                detectorDistortions,
            )
        else:
            detector = DetectorModel(detMap.box.toLsst(), distortions=detectorDistortions)
        metadata = headerToMetadata(detMap.metadata)
        visitInfo = lsst.afw.image.VisitInfo(metadata)
        lsst.afw.image.stripVisitInfoKeywords(metadata)

        return cls(slit, optics, detector, visitInfo, metadata)

    def toDatamodel(self, identity=None):
        """Convert to the pfs.datamodel representation

        Parameters
        ----------
        identity : `pfs.datamodel.CalibIdentity`, optional
            Identification of the calibration. Providing this is only necessary
            if you intend to write via the datamodel representation's ``write``
            method; other means of writing that provide a filename directly do
            not require providing an ``identity`` here.

        Returns
        -------
        detMap : `pfs.datamodel.OpticalModelDetectorMap`
            Datamodel representation of OpticalModelDetectorMap.
        """
        # Slit
        fiberId = self.getFiberId()
        fiberPitch = self.slitModel.getFiberPitch()
        fiberMin = self.slitModel.getFiberMin()
        wavelengthDispersion = self.slitModel.getWavelengthDispersion()
        wavelengthMin = self.slitModel.getWavelengthMin()
        spatialOffsets = self.slitModel.getSpatialOffsets()
        spectralOffsets = self.slitModel.getSpectralOffsets()
        slitDistortions = [dd.toDatamodel() for dd in self.slitModel.getDistortions()]

        # Optics
        spatialOptics = self.opticsModel.getSpatial()
        spectralOptics = self.opticsModel.getSpectral()
        xOptics = self.opticsModel.getX()
        yOptics = self.opticsModel.getY()
        opticsDistortions = [dd.toDatamodel() for dd in self.opticsModel.getDistortions()]

        # Detector
        box = pfs.datamodel.Box.fromLsst(self.bbox)
        dividedDetector = self.detectorModel.getIsDivided()
        rightCcd = getAffineParameters(self.detectorModel.getRightCcd())
        detectorDistortions = [dd.toDatamodel() for dd in self.detectorModel.getDistortions()]

        metadata = self.metadata.deepCopy()
        if self.visitInfo is not None:
            lsst.afw.image.setVisitInfoMetadata(metadata, self.visitInfo)

        return pfs.datamodel.OpticalModelDetectorMap(
            identity,
            fiberId, fiberPitch, fiberMin, wavelengthDispersion, wavelengthMin,
            spatialOffsets, spectralOffsets, slitDistortions,
            spatialOptics, spectralOptics, xOptics, yOptics, opticsDistortions,
            box, dividedDetector, rightCcd, detectorDistortions,
            metadata.toDict(),
        )


DetectorMap.register(OpticalModelDetectorMap)
