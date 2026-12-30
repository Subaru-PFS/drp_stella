from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import scipy.ndimage as ndimage
import scipy.signal as signal

from lsst.pex.config import Config, ConfigDictField, DictField, Field, ListField
from lsst.pipe.base import Task, Struct
from lsst.afw.image import Image, ImageF, MaskedImage
from pfs.datamodel import Identity

from .FiberTraceContinued import FiberTrace
from .FiberTraceSetContinued import FiberTraceSet
from .SpectrumSetContinued import SpectrumSet

if TYPE_CHECKING:
    from .datamodel import PfsArm
    from .DetectorMapContinued import DetectorMap


__all__ = ("ScatteredLightTask", "ScatteredLightConfig", "ScatteredLightModel", "GhostModel", "GhostConfig")


def _hats(values: np.ndarray, nodes: np.ndarray) -> list[np.ndarray]:
    """Piecewise-linear ("hat") basis functions

    Parameters
    ----------
    values : `numpy.ndarray`
        Values at which to evaluate the basis; clipped to the range of
        ``nodes``.
    nodes : `numpy.ndarray`
        Increasing node positions.

    Returns
    -------
    hats : `list` of `numpy.ndarray`
        Value of each basis function; they sum to unity.
    """
    if len(nodes) == 1:
        return [np.ones_like(values, dtype=float)]
    values = np.clip(values, nodes[0], nodes[-1])
    result = []
    for ii, node in enumerate(nodes):
        hat = np.zeros_like(values)
        if ii > 0:
            select = (values >= nodes[ii - 1]) & (values <= node)
            hat[select] = (values[select] - nodes[ii - 1])/(node - nodes[ii - 1])
        if ii < len(nodes) - 1:
            select = (values >= node) & (values <= nodes[ii + 1])
            hat[select] = (nodes[ii + 1] - values[select])/(nodes[ii + 1] - node)
        result.append(hat)
    return result


def _checkGhostNodes(uNodes, tNodes, amplitude):
    """Check a ghost's amplitude nodes, raising `ValueError` if they are bad

    The nodes must be strictly increasing (a single node means no
    dependence), and there must be ``len(uNodes)*len(tNodes)`` amplitudes.
    """
    for name, nodes in (("uNodes", uNodes), ("tNodes", tNodes)):
        if len(nodes) == 0:
            raise ValueError(f"Ghost {name} is empty")
        if np.any(np.diff(nodes) <= 0):
            raise ValueError(f"Ghost {name} are not strictly increasing: {list(nodes)}")
    if len(amplitude) != len(uNodes)*len(tNodes):
        raise ValueError(
            f"Ghost amplitude has {len(amplitude)} values; expected {len(uNodes)}*{len(tNodes)}"
        )


@dataclass
class GhostModel:
    """Model of a ghost: a blurred, possibly magnified, image of the light

    Light falling on the detector at ``(x, y)`` produces a ghost centred at
    ``(xc + magX*(x - xc) + dx, yc + magY*(y - yc) + dy)``, where ``(xc, yc)``
    is the centre of the detector, blurred by an elliptical Moffat profile
    ``(1 + (dx/alphaX)**2 + (dy/alphaY)**2)**-beta`` of unit sum. The fraction
    of the light that goes into the ghost depends on the position along the
    slit, ``u = (x - xc)/(width/2)``, and on the row, ``t = y/(height - 1)``
    (i.e., wavelength), as a sum of piecewise-linear functions with nodes
    ``uNodes`` and ``tNodes`` and non-negative coefficients ``amplitude``
    (``len(uNodes)*len(tNodes)`` of them, ``t`` varying fastest).

    With ``magX = magY = 1`` the ghost is a convolution, i.e., an off-centre
    component of the scattered-light kernel.

    Parameters
    ----------
    dx, dy : `float`
        Offset of the ghost (pixels).
    alphaX, alphaY : `float`
        Moffat scale lengths (pixels).
    beta : `float`
        Moffat index.
    magX, magY : `float`
        Magnification of the ghost image.
    uNodes, tNodes : `tuple` of `float`
        Nodes for the slit position and row dependence of the amplitude.
    amplitude : `tuple` of `float`
        Fraction of the light in the ghost at each node.
    binSize : `int`
        Binning (pixels) used to calculate the ghost; it is smooth.
    pad : `int`
        Padding (binned pixels) around the detector, to hold the ghost of
        light near the edges.
    """
    dx: float = 0.0
    dy: float = 0.0
    alphaX: float = 1000.0
    alphaY: float = 1000.0
    beta: float = 2.5
    magX: float = 1.0
    magY: float = 1.0
    uNodes: tuple[float, ...] = (-1.0, 1.0)
    tNodes: tuple[float, ...] = (0.0, 1.0)
    amplitude: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0)
    binSize: int = 16
    pad: int = 256

    def __post_init__(self):
        _checkGhostNodes(self.uNodes, self.tNodes, self.amplitude)

    @property
    def isNull(self) -> bool:
        """Does the ghost contain no light?"""
        return not np.any(np.asarray(self.amplitude) != 0)

    def calculateImage(self, source: np.ndarray) -> np.ndarray:
        """Calculate the ghost image

        Parameters
        ----------
        source : `numpy.ndarray`
            Image of the light falling on the detector (e.g., the extracted
            flux at the centre of each fiber trace).

        Returns
        -------
        ghost : `numpy.ndarray`
            Image of the ghost, the same shape as ``source``.
        """
        height, width = source.shape
        if self.isNull:
            return np.zeros_like(source, dtype=float)
        binSize = self.binSize
        pad = self.pad
        numBinY = -(-height//binSize)
        numBinX = -(-width//binSize)
        binned = np.zeros((numBinY*binSize, numBinX*binSize))
        binned[:height, :width] = source
        binned = binned.reshape(numBinY, binSize, numBinX, binSize).sum(axis=(1, 3))
        iy, ix = np.nonzero(binned)
        flux = binned[iy, ix]
        yy = (iy + 0.5)*binSize - 0.5
        xx = (ix + 0.5)*binSize - 0.5
        xCenter = 0.5*(width - 1)
        yCenter = 0.5*(height - 1)

        # Fraction of the light going into the ghost
        uu = (xx - xCenter)/(0.5*width)
        tt = yy/(height - 1)
        uHats = _hats(uu, np.asarray(self.uNodes, dtype=float))
        tHats = _hats(tt, np.asarray(self.tNodes, dtype=float))
        amplitude = np.asarray(self.amplitude, dtype=float).reshape(len(uHats), len(tHats))
        weight = np.zeros_like(flux)
        for ii, uHat in enumerate(uHats):
            for jj, tHat in enumerate(tHats):
                if amplitude[ii, jj] != 0:
                    weight += amplitude[ii, jj]*uHat*tHat

        # Ghost positions, on the padded binned grid
        shape = (numBinY + 2*pad, numBinX + 2*pad)
        gy = (yCenter + self.magY*(yy - yCenter) + self.dy + 0.5)/binSize - 0.5 + pad
        gx = (xCenter + self.magX*(xx - xCenter) + self.dx + 0.5)/binSize - 0.5 + pad
        y0 = np.floor(gy).astype(int)
        x0 = np.floor(gx).astype(int)
        fy = gy - y0
        fx = gx - x0
        good = (y0 >= 0) & (y0 < shape[0] - 1) & (x0 >= 0) & (x0 < shape[1] - 1)
        values = (flux*weight)[good]
        y0, x0, fy, fx = y0[good], x0[good], fy[good], fx[good]
        grid = np.zeros(shape[0]*shape[1])
        for yOff, yWeight in ((0, 1 - fy), (1, fy)):
            for xOff, xWeight in ((0, 1 - fx), (1, fx)):
                index = (y0 + yOff)*shape[1] + x0 + xOff
                grid += np.bincount(index, weights=values*yWeight*xWeight, minlength=grid.size)
        grid = grid.reshape(shape)

        # Blur with the Moffat profile (circular convolution on the padded grid)
        offsetY = np.fft.fftfreq(shape[0])*shape[0]*binSize
        offsetX = np.fft.fftfreq(shape[1])*shape[1]*binSize
        moffat = (1 + (offsetX[np.newaxis, :]/self.alphaX)**2 + (offsetY[:, np.newaxis]/self.alphaY)**2)
        moffat **= -self.beta
        moffat /= moffat.sum()
        grid = np.fft.irfft2(np.fft.rfft2(grid)*np.fft.rfft2(moffat), shape)
        grid /= binSize**2  # flux per pixel

        # Interpolate (bilinearly) to the pixels: the grid is separable, so
        # interpolate along the rows and then along the columns, rather than
        # building full-size coordinate arrays
        def weights(num: int, size: int) -> tuple[np.ndarray, np.ndarray]:
            coord = (np.arange(num) + 0.5)/binSize - 0.5 + pad
            index = np.clip(np.floor(coord).astype(int), 0, size - 2)
            return index, coord - index

        yIndex, yFrac = weights(height, shape[0])
        xIndex, xFrac = weights(width, shape[1])
        grid = grid[yIndex]*(1 - yFrac)[:, np.newaxis] + grid[yIndex + 1]*yFrac[:, np.newaxis]
        return np.ascontiguousarray(grid[:, xIndex]*(1 - xFrac) + grid[:, xIndex + 1]*xFrac)


@dataclass
class ScatteredLightModel:
    """Model of the scattered light

    Parameters
    ----------
    top : `float`
        Scale factor for the scattered light model at top.
    bottom : `float`
        Scale factor for the scattered light model at bottom.
    frac1 : `float`
        Fraction of the total power in the first component.
    powerLaw1 : `float`
        Power-law index (2-D) of the first component.
    soften1 : `float`
        Softening (pixels) of the first component.
    frac2 : `float`
        Fraction of the total power in the second component.
    powerLaw2 : `float`
        Power-law index (2-D) of the second component.
    soften2 : `float`
        Softening (pixels) of the second component.
    halfSize : `int`
        Half-size of the kernel (pixels).
    maskPlanes : `tuple` of `str`
        Mask planes to interpolate over.
    rejWinSize : `int`
        Window size (pixels) of the running median used as the local baseline
        when rejecting unmasked spikes. Should be no larger than the width of
        a feature that is just resolved by the instrument.
    contWinSize : `int`
        Window size (pixels) of the running median used as the continuum when
        rejecting unmasked spikes.
    rejThresh : `float`
        Rejection threshold (standard deviations) for unmasked spikes.
    rejSharpness : `float`
        Rejection threshold for unmasked spikes, as a multiple of the
        amplitude of the resolved feature at that pixel. Larger values
        preserve sharp lines at the expense of leaving spikes behind.
    rejIter : `int`
        Number of spike rejection iterations.
    innerRadius : `float`
        Radius (pixels) within which the kernel is suppressed; that part of
        the scattered light is then left to the fiber profiles, which must
        have been measured the same way.
    taperWidth : `float`
        Width (pixels) of the transition inside ``innerRadius``: the kernel is
        multiplied by a raised cosine that rises from zero at
        ``innerRadius - taperWidth`` to one at ``innerRadius``. Zero gives a
        hard cut (the kernel is zero within ``innerRadius``). The kernel is
        then at full strength outside ``innerRadius``, which should be no
        larger than the fiber profiles' radius so that no light is left to
        neither the profiles nor the kernel.
    scaleSource : `bool`
        Apply the linear ``bottom``..``top`` scaling to the rows of the source
        light before convolving (so the scattered light from each source row
        is scaled by that row's factor), rather than to the rows of the
        convolved image. The two agree near the traces, but for the broad
        part of the kernel the light reaching a row comes from sources over
        the whole detector, so scaling the output underestimates it at the
        end where the factor is smallest. The kernel fits scale the source.
    ghost : `GhostModel` or `None`
        Model of a ghost, added to the scattered light.
    """
    top: float = 1.0        # Scale factor for the scattered light model at top
    bottom: float = 1.0     # Scale factor for the scattered light model at bottom
    frac1: float = 0.048    # Fraction of the total power in the first component
    powerLaw1: float = 1.5  # Power-law index (2-D) of the first component
    soften1: float = 1.0    # Softening (pixels) of the first component
    frac2: float = 0.010    # Fraction of the total power in the second component
    powerLaw2: float = 3.0  # Power-law index (2-D) of the second component
    soften2: float = 5.0    # Softening (pixels) of the second component
    halfSize: int = 4096    # Half-size of the kernel (pixels)
    maskPlanes: tuple[str, ...] = ("BAD", "CR", "SAT", "INTRP")  # Mask planes to interpolate over
    rejWinSize: int = 5     # Baseline window for spike rejection (pixels)
    contWinSize: int = 51   # Continuum window for spike rejection (pixels)
    rejThresh: float = 5.0  # Rejection threshold for spikes (sigma)
    rejSharpness: float = 1.0  # Rejection threshold for spikes (relative to feature amplitude)
    rejIter: int = 2        # Number of spike rejection iterations
    innerRadius: float = 0.0  # Radius within which the kernel is suppressed (pixels)
    taperWidth: float = 0.0  # Width of the transition inside innerRadius (pixels); 0: hard cut
    scaleSource: bool = False  # Apply the bottom..top scaling to the source rows rather than the output rows
    ghost: GhostModel | None = None  # Ghost model

    @property
    def grid(self):
        """Return a grid of indices for the kernel

        Returns
        -------
        dx, dy : `numpy.ndarray`
            Grid of indices in x and y for the kernel.
        """
        indices = np.arange(-self.halfSize, self.halfSize + 1)
        return np.meshgrid(indices, indices)

    @staticmethod
    def _makeKernelImpl(frac, powerLaw, soften, grid, doSpectral=True):
        """Implementation of kernel generation

        Parameters
        ----------
        frac : `float`
            Fraction of the total power in the component.
        powerLaw : `float`
            Power-law index (2-D) of the component.
        soften : `float`
            Softening (pixels) of the component.
        grid : `tuple` of `numpy.ndarray`
            Grid of indices in x and y for the kernel.
        doSpectral : `bool`
            Include the spectral dimension?

        Returns
        -------
        kernel : `numpy.ndarray`
            Kernel for the scattered light model.
        """
        dx, dy = grid
        rr2 = dx**2 + soften**2
        if doSpectral:
            rr2 += dy**2
        rr2 = np.maximum(rr2, 1.0)  # Avoid division by zero
        kernel = rr2**(-powerLaw/2)
        kernel *= frac/np.sum(kernel)
        return kernel

    def makeKernel1(self):
        """Make the kernel for the first component

        Returns
        -------
        kernel : `numpy.ndarray`
            Kernel for the first component of the scattered light model.
        """
        return self._makeKernelImpl(self.frac1, self.powerLaw1, self.soften1, self.grid, doSpectral=True)

    def makeKernel2(self):
        """Make the kernel for the second component

        Returns
        -------
        kernel : `numpy.ndarray`
            Kernel for the second component of the scattered light model.
        """
        return self._makeKernelImpl(self.frac2, self.powerLaw2, self.soften2, self.grid, doSpectral=True)

    def makeKernel(self):
        """Make the kernel for the scattered light model

        Returns
        -------
        kernel : `numpy.ndarray`
            Kernel for the scattered light model.
        """
        kernel = self.makeKernel1()
        if self.frac2 != 0:
            kernel += self.makeKernel2()
        if self.innerRadius > 0:
            dx, dy = self.grid
            kernel *= self.taper(np.hypot(dx, dy))
        return kernel

    def taper(self, radius: np.ndarray) -> np.ndarray:
        """Multiplier applied to the kernel as a function of radius

        Zero within ``innerRadius - taperWidth``, one from ``innerRadius``
        outwards, and a raised cosine in between; a step at ``innerRadius``
        if ``taperWidth`` is zero.

        Parameters
        ----------
        radius : `numpy.ndarray`
            Distance from the kernel centre (pixels).

        Returns
        -------
        taper : `numpy.ndarray`
            Multiplier, between 0 and 1.
        """
        radius = np.asarray(radius, dtype=float)
        if self.innerRadius <= 0:
            return np.ones_like(radius)
        if self.taperWidth <= 0:
            return np.where(radius < self.innerRadius, 0.0, 1.0)
        start = max(self.innerRadius - self.taperWidth, 0.0)
        width = self.innerRadius - start
        phase = np.clip((radius - start)/width, 0.0, 1.0)
        return 0.5*(1.0 - np.cos(np.pi*phase))

    def findSpikes(self, values: np.ndarray, bad: np.ndarray, noise: np.ndarray) -> np.ndarray:
        """Find narrow spikes that the mask missed

        A pixel is flagged only if it is both statistically significant and
        sharper than the instrument can produce: a feature that is resolved by
        the line-spread function departs from a narrow running median by only
        a fraction of its amplitude, while a one or two pixel spike (an
        unmasked cosmic ray, a hot or cold pixel) departs from it by its full
        amplitude. Negative excursions must in addition lie significantly
        below the continuum, so that the valley between two blended lines is
        not mistaken for a spike.

        Parameters
        ----------
        values : `numpy.ndarray` of `float`
            Flux of a single spectrum.
        bad : `numpy.ndarray` of `bool`
            Pixels that are already known to be bad. These are excluded from
            the statistics (so they cannot bias the filters) and are never
            flagged again.
        noise : `numpy.ndarray` of `float`
            Standard deviation of each pixel; zero where it is not known.

        Returns
        -------
        spikes : `numpy.ndarray` of `bool`
            Pixels newly identified as bad.
        """
        spikes = np.zeros_like(bad)
        good = np.nonzero(~bad)[0]
        if good.size < self.rejWinSize:
            return spikes
        # Work on the good pixels alone: the bad pixels have not been
        # interpolated yet, and interpolating them first would let a spike
        # next to a masked region hide behind its own interpolation.
        flux = values[good]
        contWinSize = min(self.contWinSize, 2*((good.size - 1)//2) + 1)
        baseline = ndimage.median_filter(flux, size=self.rejWinSize, mode="mirror")
        continuum = ndimage.median_filter(flux, size=contWinSize, mode="mirror")
        resid = flux - baseline
        scale = 1.4826*np.median(np.abs(resid - np.median(resid)))  # Robust standard deviation
        if not np.isfinite(scale) or scale < 0:
            scale = 0.0
        threshold = self.rejThresh*np.maximum(scale, noise[good])
        # A resolved feature stands above the continuum in the running median
        # as well, so allow deviations of that size without rejecting.
        limit = np.maximum(threshold, self.rejSharpness*np.abs(baseline - continuum))
        spikes[good] = (
            (resid > limit) | ((resid < -limit) & (continuum - flux > limit))
        ) & (threshold > 0)
        return spikes

    def cleanFlux(self, pfsArm: "PfsArm") -> np.ndarray:
        """Clean the spectra for use in the scattered light model

        Masked pixels, non-finite pixels and spikes that the mask missed are
        replaced by linear interpolation over the neighbouring good pixels: a
        single wild pixel would otherwise be smeared over the entire detector
        by the convolution with the kernel. Pixels beyond the last good pixel
        at either end are set to zero, as is a spectrum that is entirely bad.

        Parameters
        ----------
        pfsArm : `PfsArm`
            Spectra to clean; not modified.

        Returns
        -------
        flux : `numpy.ndarray` of `float`
            Cleaned flux.
        """
        badBitMask = pfsArm.flags.get(*self.maskPlanes)
        rows = np.arange(pfsArm.length, dtype=float)
        flux = np.empty_like(pfsArm.flux)
        for ii, (flx, msk, var) in enumerate(zip(pfsArm.flux, pfsArm.mask, pfsArm.variance)):
            values = flx.astype(float)  # Copy, so that the input is left alone
            bad = ((msk & badBitMask) != 0) | ~np.isfinite(values)
            noise = np.sqrt(np.where(np.isfinite(var) & (var > 0), var, 0.0))
            for _ in range(self.rejIter):
                spikes = self.findSpikes(values, bad, noise)
                if not np.any(spikes):
                    break
                bad |= spikes
            if np.all(bad):
                flux[ii] = 0.0
                continue
            values[bad] = np.interp(rows[bad], rows[~bad], values[~bad], 0.0, 0.0)
            flux[ii] = values
        return flux

    def calculateImage(self, pfsArm: "PfsArm", detectorMap: "DetectorMap") -> Image:
        """Calculate the scattered light model image

        Parameters
        ----------
        pfsArm : `PfsArm`
            pfsArm from which to calculate the image.
        detectorMap : `DetectorMap`
            Mapping of fiberId,wavelength to x,y.

        Returns
        -------
        model : `Image`
            Scattered light model image.
        """
        dims = detectorMap.getBBox().getDimensions()

        traces = FiberTraceSet(len(pfsArm))
        for fid in pfsArm.fiberId:
            centers = detectorMap.getXCenter(fid)
            traces.add(FiberTrace.boxcar(fid, dims, 0.5, centers))

        # Interpolate over masked pixels and unmasked spikes
        pfsArm.flux = self.cleanFlux(pfsArm)

        spectra = SpectrumSet.fromPfsArm(pfsArm)
        model = spectra.makeImage(dims, traces).array
        source = model  # the light falling on the detector, before any gap is inserted

        width = dims.getX()
        height = dims.getY()
        self.scale = np.interp(np.arange(0, height), [0, height-1], [self.bottom, self.top])[:, np.newaxis]
        if self.scaleSource:
            model = self.scale*model
        xGap: int | None = None
        from .LayeredDetectorMapContinued import LayeredDetectorMap  # import here to avoid circular import
        if isinstance(detectorMap, LayeredDetectorMap):
            xGap = -int(detectorMap.rightCcd.getTranslation().getX() + 0.5)
            # Assume that the yGap is small
            height, width = model.shape
            gapped = np.zeros((height, width + xGap))
            gapped[:, 0:width//2] = model[:, 0:width//2]
            gapped[:, -width//2:] = model[:, -width//2:]
            model = gapped

        # Convolve; zero-padded but that's OK as we're using a model with a background of zero
        scattered = signal.convolve(model, self.makeKernel(), mode='same')
        if not self.scaleSource:
            scattered *= self.scale

        if xGap is not None:
            ungapped = np.zeros((height, width))
            ungapped[:, 0:width//2] = scattered[:, 0:width//2]
            ungapped[:, -width//2:] = scattered[:, -width//2:]
            scattered = ungapped

        if self.ghost is not None and not self.ghost.isNull:
            scattered = scattered + self.ghost.calculateImage(source)

        return ImageF(scattered.astype(np.float32))


class GhostConfig(Config):
    """Configuration for a ghost; see `GhostModel`"""
    dx = Field(dtype=float, default=0.0, doc="Offset of the ghost in x (pixels)")
    dy = Field(dtype=float, default=0.0, doc="Offset of the ghost in y (pixels)")
    alphaX = Field(dtype=float, default=1000.0, doc="Moffat scale length in x (pixels)")
    alphaY = Field(dtype=float, default=1000.0, doc="Moffat scale length in y (pixels)")
    beta = Field(dtype=float, default=2.5, doc="Moffat index")
    magX = Field(dtype=float, default=1.0, doc="Magnification of the ghost image in x")
    magY = Field(dtype=float, default=1.0, doc="Magnification of the ghost image in y")
    uNodes = ListField(dtype=float, default=[-1.0, 1.0],
                       doc="Nodes in slit position, (x - xCenter)/(width/2), for the amplitude")
    tNodes = ListField(dtype=float, default=[0.0, 1.0], doc="Nodes in row/(height - 1) for the amplitude")
    amplitude = ListField(
        dtype=float,
        default=[0.0, 0.0, 0.0, 0.0],
        doc="Fraction of the light in the ghost at each (uNode, tNode); tNodes vary fastest",
    )
    binSize = Field(dtype=int, default=16, doc="Binning (pixels) used to calculate the ghost")
    pad = Field(dtype=int, default=256, doc="Padding (binned pixels) around the detector")
    scaleDates = ListField(
        dtype=str,
        default=[],
        doc="Dates (ISO, increasing) at which scaleValues are given; the ghost's strength changes with time. "
            "Empty means no time dependence",
    )
    scaleValues = ListField(
        dtype=float,
        default=[],
        doc="Factor applied to amplitude at each of scaleDates; linearly interpolated in time, and held "
            "constant before the first and after the last date",
    )

    def validate(self):
        super().validate()
        _checkGhostNodes(self.uNodes, self.tNodes, self.amplitude)
        if len(self.scaleDates) != len(self.scaleValues):
            raise ValueError(
                f"Ghost scaleDates ({len(self.scaleDates)}) and scaleValues ({len(self.scaleValues)}) "
                "differ in length"
            )
        if len(self.scaleDates) > 1 and np.any(np.diff(self._scaleMjd()) <= 0):
            raise ValueError(f"Ghost scaleDates are not increasing: {list(self.scaleDates)}")

    def _scaleMjd(self) -> np.ndarray:
        """Return scaleDates as MJD"""
        from astropy.time import Time
        return Time(list(self.scaleDates), scale="tai").mjd

    def getScale(self, obsTime: str | None = None) -> float:
        """Return the factor applied to the amplitude at a time

        Parameters
        ----------
        obsTime : `str`, optional
            Time of the observation (ISO). If not provided (or the datamodel's
            ``Identity.defaultObsTime``), or if there are no ``scaleDates``,
            the factor is unity.

        Returns
        -------
        scale : `float`
            Factor applied to the amplitude.
        """
        if not self.scaleDates or not obsTime or obsTime == Identity.defaultObsTime:
            return 1.0
        from astropy.time import Time
        mjd = Time(obsTime, scale="tai").mjd
        return float(np.interp(mjd, self._scaleMjd(), self.scaleValues))

    def makeModel(self, obsTime: str | None = None) -> GhostModel:
        """Construct the ghost model

        Parameters
        ----------
        obsTime : `str`, optional
            Time of the observation (ISO), used to scale the amplitude; see
            ``scaleDates``.
        """
        scale = self.getScale(obsTime)
        return GhostModel(
            dx=self.dx, dy=self.dy, alphaX=self.alphaX, alphaY=self.alphaY, beta=self.beta,
            magX=self.magX, magY=self.magY, uNodes=tuple(self.uNodes), tNodes=tuple(self.tNodes),
            amplitude=tuple(scale*aa for aa in self.amplitude), binSize=self.binSize, pad=self.pad,
        )


class ScatteredLightConfig(Config):
    top = DictField(
        keytype=str,
        itemtype=float,
        default=dict(
            default=1.0,
            b1=1.0, b2=1.0, b3=1.0, b4=1.0,
            r1=0.8, r2=0.8, r3=0.8, r4=0.8,
            n1=1.0, n2=1.0, n3=1.0, n4=1.0,
            m1=0.9, m2=0.9, m3=0.9, m4=0.9,
        ),
        doc="Scale factor for the scattered light model at top, indexed by camera name or 'default'",
    )
    bottom = DictField(
        keytype=str,
        itemtype=float,
        default=dict(
            default=1.0,
            b1=1.0, b2=1.0, b3=1.0, b4=1.0,
            r1=1.2, r2=1.2, r3=1.2, r4=1.2,
            n1=1.0, n2=1.0, n3=1.0, n4=1.0,
            m1=1.1, m2=1.1, m3=1.1, m4=1.1,
        ),
        doc="Scale factor for the scattered light model at bottom, indexed by camera name or 'default'",
    )
    frac1 = DictField(
        keytype=str,
        itemtype=float,
        default=dict(
            default=0.048,
            b1=0.054, b2=0.050, b3=0.060, b4=0.085,
            r1=0.032, r2=0.040, r3=0.048, r4=0.058,
            n1=0.065, n2=0.055, n3=0.050, n4=0.060,
            m1=0.040, m2=0.040, m3=0.055, m4=0.062,
        ),
        doc="Fraction of the total power in the first component, indexed by camera name or 'default'",
    )
    powerLaw1 = DictField(
        keytype=str,
        itemtype=float,
        default=dict(default=1.5),
        doc="Power-law index (2-D) of the first component, indexed by camera name or 'default'",
    )
    soften1 = DictField(
        keytype=str,
        itemtype=float,
        default=dict(default=1.0),
        doc="Softening (pixels) of the first component, indexed by camera name or 'default'",
    )
    frac2 = DictField(
        keytype=str,
        itemtype=float,
        default=dict(
            default=0.01,
            b1=0.026, b2=0.055, b3=0.032, b4=0.050,
            r1=0.027, r2=0.020, r3=0.013, r4=0.026,
            n1=0.010, n2=0.010, n3=0.010, n4=0.017,
            m1=0.025, m2=0.020, m3=0.014, m4=0.021,
        ),
        doc="Fraction of the total power in the second component, indexed by camera name or 'default'",
    )
    powerLaw2 = DictField(
        keytype=str,
        itemtype=float,
        default=dict(default=3.0),
        doc="Power-law index (2-D) of the second component, indexed by camera name or 'default'",
    )
    soften2 = DictField(
        keytype=str,
        itemtype=float,
        default=dict(default=5.0),
        doc="Softening (pixels) of the second component, indexed by camera name or 'default'",
    )
    innerRadius = DictField(
        keytype=str,
        itemtype=float,
        default=dict(default=0.0),
        doc="Radius (pixels) within which the kernel is suppressed, indexed by camera name or 'default'; "
            "that part of the scattered light is left to the fiber profiles, which must have been measured "
            "that way",
    )
    taperWidth = DictField(
        keytype=str,
        itemtype=float,
        default=dict(default=0.0),
        doc="Width (pixels) of the raised-cosine transition inside innerRadius (zero at "
            "innerRadius - taperWidth, one at innerRadius), indexed by camera name or 'default'; "
            "0 gives a hard cut",
    )
    scaleSource = DictField(
        keytype=str,
        itemtype=bool,
        default=dict(default=False),
        doc="Apply the bottom..top scaling to the rows of the source light before convolving, rather than "
            "to the rows of the convolved image, indexed by camera name or 'default'",
    )
    ghost = ConfigDictField(
        keytype=str,
        itemtype=GhostConfig,
        default={},
        doc="Ghost models, indexed by camera name (no ghost if absent)",
    )
    halfSize = Field(dtype=int, default=4096, doc="Half-size of the kernel")
    mask = ListField(
        dtype=str,
        default=["BAD", "CR", "SAT", "INTRP"],
        doc="Mask planes to interpolate over when building the scattered light model",
    )
    rejWinSize = Field(
        dtype=int,
        default=5,
        doc="Window size (pixels) of the running median used as the local baseline when rejecting "
            "unmasked spikes; should be no larger than a feature that is just resolved",
    )
    contWinSize = Field(
        dtype=int,
        default=51,
        doc="Window size (pixels) of the running median used as the continuum when rejecting "
            "unmasked spikes",
    )
    rejThresh = Field(dtype=float, default=5.0, doc="Rejection threshold (sigma) for unmasked spikes")
    rejSharpness = Field(
        dtype=float,
        default=1.0,
        doc="Rejection threshold for unmasked spikes, as a multiple of the amplitude of the resolved "
            "feature at that pixel; larger values preserve sharp lines but leave more spikes behind",
    )
    rejIter = Field(dtype=int, default=2, doc="Number of spike rejection iterations")

    def getValue(self, name: str, camera: str) -> float:
        """Get a value for a camera from the configuration

        Parameters
        ----------
        name : `str`
            Name of the value to get. Options: ``scale``, ``frac1``,
            ``powerLaw1``, ``soften1``, ``frac2``, ``powerLaw2``, ``soften2``.
        camera : `str`
            Name of the camera, e.g., ``r3``, ``n1``, etc.

        Returns
        -------
        value : `float`
            Value for the camera.
        """
        attr = getattr(self, name)
        if camera in attr:
            return attr[camera]
        return attr["default"]

    def getModel(self, arm: str, spectrograph: int, obsTime: str | None = None) -> ScatteredLightModel:
        """Get the scattered light model for a camera

        Parameters
        ----------
        arm : `str`
            Arm of the spectrograph (``b``, ``r``, ``n``, ``m``).
        spectrograph : `int`
            Spectrograph number (1, 2, 3, 4).
        obsTime : `str`, optional
            Time of the observation (ISO); sets the strength of a ghost that
            changes with time (``GhostConfig.scaleDates``).

        Returns
        -------
        model : `ScatteredLightModel`
            Scattered light model for the camera.
        """
        camera = f"{arm}{spectrograph}"
        return ScatteredLightModel(
            top=self.getValue("top", camera),
            bottom=self.getValue("bottom", camera),
            frac1=self.getValue("frac1", camera),
            powerLaw1=self.getValue("powerLaw1", camera),
            soften1=self.getValue("soften1", camera),
            frac2=self.getValue("frac2", camera),
            powerLaw2=self.getValue("powerLaw2", camera),
            soften2=self.getValue("soften2", camera),
            halfSize=self.halfSize,
            maskPlanes=tuple(self.mask),
            rejWinSize=self.rejWinSize,
            contWinSize=self.contWinSize,
            rejThresh=self.rejThresh,
            rejSharpness=self.rejSharpness,
            rejIter=self.rejIter,
            innerRadius=self.getValue("innerRadius", camera),
            taperWidth=self.getValue("taperWidth", camera),
            scaleSource=self.getValue("scaleSource", camera),
            ghost=self.ghost[camera].makeModel(obsTime) if camera in self.ghost else None,
        )


class ScatteredLightTask(Task):
    ConfigClass = ScatteredLightConfig
    _DefaultName = "scatteredLight"

    def run(
        self, image: MaskedImage, pfsArm: "PfsArm", detectorMap: "DetectorMap", obsTime: str | None = None
    ) -> Struct:
        """Subtract the scattered light in an image

        No subtraction is performed if the scattered light scale factor is zero.

        The model's scale factors (``top``, ``bottom``) and the mean and maximum
        of the subtracted model image (``modelMean``, ``modelMax``; zero when
        nothing is subtracted) are recorded in the task metadata; a task that
        is run several times keeps those of the last run.

        Parameters
        ----------
        image : `MaskedImage`
            Image from which to subtract the scattered light; modified.
        pfsArm : `PfsArm`
            Spectra from which to estimate the scattered light.
        detectorMap : `DetectorMap`
            Mapping of fiberId,wavelength to x,y.
        obsTime : `str`, optional
            Time of the observation (ISO), for a ghost whose strength changes
            with time; defaults to ``pfsArm.identity.obsTime``.

        Returns
        -------
        model : `Image`
            Scattered light model image.
        """
        identity = pfsArm.identity
        if obsTime is None:
            obsTime = getattr(identity, "obsTime", None)
        model = self.config.getModel(identity.arm, identity.spectrograph, obsTime)
        self.metadata["top"] = float(model.top)
        self.metadata["bottom"] = float(model.bottom)
        noGhost = model.ghost is None or model.ghost.isNull
        if model.top == 0.0 and model.bottom == 0.0 and noGhost:
            self.log.warn("Scattered light model scale is zero and there is no ghost; not subtracting")
            self.metadata["modelMean"] = 0.0
            self.metadata["modelMax"] = 0.0
            return Struct(model=None)
        self.log.info("Subtracting scattered light model: %s", model)
        modelImage = model.calculateImage(pfsArm, detectorMap)
        image -= modelImage
        self.metadata["modelMean"] = float(np.nanmean(modelImage.array))
        self.metadata["modelMax"] = float(np.nanmax(modelImage.array))
        return Struct(model=modelImage)
