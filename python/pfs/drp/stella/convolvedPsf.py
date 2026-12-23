import pickle
from typing import Optional

import numpy as np
import scipy.signal

import lsst.afw.math as afwMath
from lsst.afw.detection import Psf
from lsst.afw.fits import MemFileManager
from lsst.afw.image import Color, ImageD
from lsst.afw.typehandling import StorableHelperFactory
from lsst.geom import Box2I, Extent2D, Extent2I, Point2D, Point2I
from lsst.meas.algorithms import ImagePsf

__all__ = ("ConvolvedPsf", "correlateWithKernel")


def correlateWithKernel(
    image: ImageD,
    kernel: afwMath.Kernel,
    position: Point2D,
    normalize: bool = False,
) -> ImageD:
    """Correlate an image with a kernel realized at a position

    This follows the convention of `lsst.afw.math.convolve` (which is
    actually a correlation): a kernel with a first moment of ``+dx`` shifts
    the image by ``-dx``. The "full" correlation is returned (the bounding
    box is grown by the half-size of the kernel), so the result is not
    truncated.

    Parameters
    ----------
    image : `lsst.afw.image.Image`
        Image to correlate.
    kernel : `lsst.afw.math.Kernel`
        Kernel with which to correlate. Its dimensions must be odd, and its
        center must be in the middle.
    position : `lsst.geom.Point2D`
        Position at which to realize the kernel.
    normalize : `bool`, optional
        Normalize the kernel to unit sum? If the kernel sums to zero, the
        result is NaN.

    Returns
    -------
    correlated : `lsst.afw.image.ImageD`
        Correlated image, in the parent frame.
    """
    kernelImage = ImageD(kernel.getDimensions())
    kernel.computeImage(kernelImage, False, position.getX(), position.getY())
    kernelArray = kernelImage.array
    if any(size % 2 == 0 for size in kernelArray.shape):
        raise ValueError(f"Kernel dimensions must be odd; got {kernelArray.shape}")
    center = kernel.getCtr()
    if center.getX() != kernelArray.shape[1] // 2 or center.getY() != kernelArray.shape[0] // 2:
        raise ValueError(f"Kernel center {center} is not in the middle of {kernelArray.shape}")
    if normalize:
        kernelSum = kernelArray.sum()
        kernelArray = kernelArray / kernelSum if kernelSum != 0 else np.full_like(kernelArray, np.nan)
    bbox = image.getBBox()
    bbox.grow(Extent2I(kernelArray.shape[1] // 2, kernelArray.shape[0] // 2))
    correlated = ImageD(bbox)
    correlated.array[:] = scipy.signal.correlate2d(image.array, kernelArray, mode="full")
    return correlated


def _toBytes(obj) -> bytes:
    """Serialize a persistable object (e.g., a `Psf` or `Kernel`) to bytes"""
    manager = MemFileManager()
    obj.writeFits(manager)
    return bytes(manager.getData())


def _fromBytes(cls, data: bytes):
    """Deserialize a persistable object (e.g., a `Psf` or `Kernel`)"""
    manager = MemFileManager(len(data))
    manager.setData(data, len(data))
    return cls.readFits(manager)


class ConvolvedPsf(ImagePsf):
    """A PSF convolved with a spatially-varying kernel

    This represents the PSF of an exposure (the "target") that has been
    PSF-matched to another exposure (the "reference") with PSF ``psf``, e.g.,
    by `pfs.drp.stella.psfMatch.PsfMatchTask`. The kernel is applied as
    `lsst.afw.math.convolve` applies it (which is a correlation), and is
    normalized to unit sum.

    A PSF-matching kernel includes the shift between the reference and the
    target, but a PSF model is centered on the requested position. We
    therefore realize ``psf`` and ``kernel`` at the requested position plus
    the first moment of the kernel (approximately, the corresponding position
    in the reference), so that the convolved PSF is centered (to within the
    accuracy of the first moment of ``psf``) on the requested position,
    without any interpolation that would change its shape. If the
    target was warped onto the reference before measuring the kernel (as in
    `pfs.drp.stella.psfMatchCalibs.PsfMatchCalibsTask` with ``doWarp``), the
    shift of the warp is not included; it is only a few pixels, over which
    the PSF varies negligibly.

    Parameters
    ----------
    psf : `lsst.afw.detection.Psf`
        PSF of the reference exposure.
    kernel : `lsst.afw.math.Kernel`
        PSF-matching kernel, which takes the reference to the target. The
        dimensions must be odd, with the center in the middle.
    """

    _factory = StorableHelperFactory("pfs.drp.stella.convolvedPsf", "ConvolvedPsf")

    def __init__(self, psf: Psf, kernel: afwMath.Kernel):
        ImagePsf.__init__(self)
        if not isinstance(psf, Psf):
            raise TypeError(f"psf must be an lsst.afw.detection.Psf; got {type(psf)}")
        if not isinstance(kernel, afwMath.Kernel):
            raise TypeError(f"kernel must be an lsst.afw.math.Kernel; got {type(kernel)}")
        width, height = kernel.getWidth(), kernel.getHeight()
        if width % 2 == 0 or height % 2 == 0:
            raise ValueError(f"Kernel dimensions must be odd; got {width}x{height}")
        self._psf = psf
        self._kernel = kernel

    @property
    def psf(self) -> Psf:
        """PSF of the reference exposure"""
        return self._psf

    @property
    def kernel(self) -> afwMath.Kernel:
        """PSF-matching kernel"""
        return self._kernel

    # Storable overrides

    def isPersistable(self) -> bool:
        return True

    def _getPersistenceName(self) -> str:
        return "ConvolvedPsf"

    def _getPythonModule(self) -> str:
        return "pfs.drp.stella.convolvedPsf"

    def _write(self) -> bytes:
        # Neither Psf nor Kernel can be pickled directly, so we serialize them to FITS in memory.
        return pickle.dumps((_toBytes(self._psf), _toBytes(self._kernel)))

    @staticmethod
    def _read(data: bytes) -> "ConvolvedPsf":
        psfData, kernelData = pickle.loads(data)
        return ConvolvedPsf(_fromBytes(Psf, psfData), _fromBytes(afwMath.Kernel, kernelData))

    # ImagePsf overrides

    def __deepcopy__(self, meta=None) -> "ConvolvedPsf":
        return ConvolvedPsf(self._psf.clone(), self._kernel.clone())

    def resized(self, width: int, height: int) -> "ConvolvedPsf":
        kernelWidth, kernelHeight = self._kernel.getWidth(), self._kernel.getHeight()
        return ConvolvedPsf(
            self._psf.resized(max(1, width - kernelWidth + 1), max(1, height - kernelHeight + 1)),
            self._kernel.clone(),
        )

    def _doComputeImage(self, position: Point2D, color: Optional[Color] = None) -> ImageD:
        source = position + self.getKernelShift(position)
        image = self._psf.computeImage(source) if color is None else self._psf.computeImage(source, color)
        return correlateWithKernel(image, self._kernel, source, normalize=True)

    def _doComputeKernelImage(self, position: Point2D, color: Optional[Color] = None) -> ImageD:
        # Realize the image at the nearest pixel center, so it is centered on a pixel; then move it
        # so that pixel is at (0, 0).
        center = Point2I(int(np.round(position.getX())), int(np.round(position.getY())))
        image = self._doComputeImage(Point2D(center), color)
        image.setXY0(image.getXY0() - Extent2I(center))
        return image

    def _doComputeBBox(self, position: Point2D, color: Optional[Color] = None) -> Box2I:
        return self._doComputeKernelImage(position, color).getBBox()

    def getAveragePosition(self) -> Point2D:
        return self._psf.getAveragePosition()

    def getKernelShift(self, position: Point2D) -> Extent2D:
        """Return the first moment of the kernel at a position

        This is the shift between the target and the reference: the
        kernel, realized at ``position + shift``, shifts the image by
        ``-shift``. It is calculated iteratively, since the kernel varies.

        Parameters
        ----------
        position : `lsst.geom.Point2D`
            Position in the target.

        Returns
        -------
        shift : `lsst.geom.Extent2D`
            First moment of the kernel (pixels). Zero if the kernel's sum or
            first moment is not finite.
        """
        image = ImageD(self._kernel.getDimensions())
        center = self._kernel.getCtr()
        yy, xx = np.indices(image.array.shape)
        xx = xx - center.getX()
        yy = yy - center.getY()
        shift = Extent2D(0.0, 0.0)
        for _ in range(2):
            source = position + shift
            self._kernel.computeImage(image, False, source.getX(), source.getY())
            kernelSum = image.array.sum()
            if kernelSum == 0:
                return Extent2D(0.0, 0.0)
            dx = np.sum(image.array * xx) / kernelSum
            dy = np.sum(image.array * yy) / kernelSum
            if not np.isfinite(dx) or not np.isfinite(dy):
                return Extent2D(0.0, 0.0)
            shift = Extent2D(dx, dy)
        return shift
