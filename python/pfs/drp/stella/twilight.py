"""Measure wavelength offsets from twilight spectra

Twilight spectra are scattered sunlight, so the solar absorption lines (plus
some night-sky emission) provide a wavelength reference in every fiber. We
fit each spectrum, in a set of wavelength windows, with a linear combination
of a solar template and a night-sky emission template, each multiplied by a
low-order polynomial, and with a common wavelength offset.

`measureTwilightOffsets` (configured by `MeasureTwilightOffsetsConfig`) is the
main entry point; `fitWavelengthOffset` does the fit for a single spectrum and
window.
"""

import logging
import os
from typing import Iterable, Optional

import numpy as np
from scipy.optimize import minimize_scalar

from lsst.pex.config import Config, DictField, Field, ListField
from lsst.pipe.base import Struct
from lsst.utils import getPackageDir

from pfs.datamodel.pfsFiberArray import PfsFiberArray
from pfs.datamodel.pfsFiberArraySet import PfsFiberArraySet
from pfs.datamodel.pfsSimpleSpectrum import PfsSimpleSpectrum

from .atmosphere import AtmosphericTransmission
from .interpolate import Interpolator
from .lsf import GaussianLsf, LsfDict

__all__ = (
    "MeasureTwilightOffsetsConfig",
    "loadSolarTemplate",
    "loadSkyTemplate",
    "loadAtmosphere",
    "fitWavelengthOffset",
    "measureTwilightOffsets",
)

_LOG = logging.getLogger(__name__)


class MeasureTwilightOffsetsConfig(Config):
    """Configuration for `measureTwilightOffsets`"""

    # fmt: off
    wavelength = ListField(
        dtype=float,
        default=[
            # Blue arm: lots of solar absorption lines
            400.0, 420.0, 440.0, 460.0, 480.0, 500.0, 520.0, 540.0, 560.0,
            # Red/MR arm
            655.0, 859.0,  # Halpha and Calcium triplet
            735.0, 795.0, 836.0, 890.0, 945.0,  # Sky lines, avoiding telluric bands
        ],
        doc="Central wavelength of each fitting window (nm); windows that extend beyond the "
        "wavelength range of the spectra are dropped",
    )
    # fmt: on
    halfWidth = ListField(
        dtype=float,
        default=[10.0] * 9 + [10.0, 20.0, 15.0, 15.0, 10.0, 15.0, 15.0],
        doc="Half-width of each fitting window (nm)",
    )
    lsfWidth = DictField(
        keytype=str,
        itemtype=float,
        default=dict(b=0.081, r=0.109, m=0.059, n=0.109),
        doc="Gaussian LSF sigma (nm) for each arm, used if no LSF is provided",
    )
    solarTemplate = Field(
        dtype=str,
        optional=True,
        default=None,
        doc="Filename of the raw (not LSF-convolved) solar template; if not set, the template in "
        "drp_pfs_data is used",
    )
    skyTemplate = Field(
        dtype=str,
        optional=True,
        default=None,
        doc="Filename of the LSF-convolved night-sky emission template; if not set, the template in "
        "drp_pfs_data is used",
    )
    atmosphere = Field(
        dtype=str,
        optional=True,
        default=None,
        doc="Filename of the atmospheric transmission model; if not set, the model in drp_pfs_data is "
        "used. Only used if a zenith distance is provided.",
    )
    pwv = Field(
        dtype=float,
        default=3.0,
        doc="Precipitable water vapor (mm) for the atmospheric transmission; the fits don't constrain "
        "this well, so it is fixed",
    )
    maxOffset = Field(dtype=float, default=0.1, doc="Maximum wavelength offset to search for, +/- (nm)")
    priorOffset = Field(
        dtype=float,
        default=0.05,
        doc="Width (sigma) of the Gaussian prior on the wavelength offset, centered on zero (nm)",
    )
    mask = ListField(
        dtype=str,
        default=["BAD", "SAT", "CR", "SUSPECT", "NO_DATA"],
        doc="Mask planes to reject in the spectra",
    )
    solarMask = ListField(dtype=str, default=["NO_DATA"], doc="Mask planes to reject in the solar template")
    skyMask = ListField(
        dtype=str,
        default=["BAD", "SAT", "CR", "SUSPECT", "NO_DATA"],
        doc="Mask planes to reject in the sky template",
    )
    resampleOrder = Field(
        dtype=int,
        default=1,
        doc="Order of the resampling kernel for the templates (1 is linear, >=2 are Lanczos)",
    )
    solarFluxOrder = Field(dtype=int, default=2, doc="Order of the polynomial multiplying the solar template")
    skyFluxOrder = Field(dtype=int, default=2, doc="Order of the polynomial multiplying the sky template")
    curvatureStepFraction = Field(
        dtype=float,
        default=0.02,
        doc="Spacing of the points used to measure the curvature of the log-likelihood (which "
        "provides the offset error), as a fraction of the search range (2*maxOffset)",
    )
    curvatureNumPoints = Field(
        dtype=int,
        default=7,
        doc="Number of points used to measure the curvature of the log-likelihood",
    )
    lsfWidthRelTol = Field(
        dtype=float,
        default=1.0e-3,
        doc="Relative tolerance for treating LSF widths as equal, so that fibers with essentially the "
        "same LSF share a single convolution of the solar template; 0 convolves for each fiber",
    )

    def validate(self):
        super().validate()
        if len(self.wavelength) != len(self.halfWidth):
            raise ValueError(
                f"Length mismatch between wavelength ({len(self.wavelength)}) and "
                f"halfWidth ({len(self.halfWidth)})"
            )


def loadSolarTemplate(filename: Optional[str] = None) -> PfsSimpleSpectrum:
    """Load the solar template spectrum

    Parameters
    ----------
    filename : `str`, optional
        Path to the template. Defaults to the raw (not LSF-convolved) solar
        spectrum in ``drp_pfs_data``.

    Returns
    -------
    template : `PfsSimpleSpectrum`
        Solar template spectrum.
    """
    if filename is None:
        filename = os.path.join(getPackageDir("drp_pfs_data"), "templates", "solar_spectrum.fits")
    return PfsSimpleSpectrum.readFits(filename)


def loadSkyTemplate(filename: Optional[str] = None) -> PfsSimpleSpectrum:
    """Load the night-sky emission template spectrum

    Parameters
    ----------
    filename : `str`, optional
        Path to the template. Defaults to the (LSF-convolved) sky spectrum in
        ``drp_pfs_data``.

    Returns
    -------
    template : `PfsSimpleSpectrum`
        Sky template spectrum.
    """
    if filename is None:
        filename = os.path.join(getPackageDir("drp_pfs_data"), "templates", "sky_spectrum.fits")
    return PfsSimpleSpectrum.readFits(filename)


def loadAtmosphere(filename: Optional[str] = None) -> AtmosphericTransmission:
    """Load the atmospheric transmission model

    Parameters
    ----------
    filename : `str`, optional
        Path to the model. Defaults to the model in ``drp_pfs_data``.

    Returns
    -------
    atmosphere : `AtmosphericTransmission`
        Atmospheric transmission model.
    """
    if filename is None:
        filename = os.path.join(getPackageDir("drp_pfs_data"), "atmosphere", "pfs_atmosphere.fits")
    return AtmosphericTransmission.fromFits(filename)


def safeInterpolationMask(
    interpolator: Interpolator,
    bad: np.ndarray,
    wavelength: np.ndarray,
    minOffset: float,
    maxOffset: float,
    halfSize: int,
) -> np.ndarray:
    """Identify points that can be safely interpolated for any trial offset

    A point is unsafe if, for some offset within ``[minOffset, maxOffset]``,
    the interpolation kernel's window would include a masked template sample
    or reach outside the template's wavelength domain. Excluding such points
    once, up front, for the entire offset search range (rather than
    recomputing which points are usable at each trial offset) keeps the set
    of points used in the fit fixed: if it were instead recomputed at each
    trial offset, a masked sample entering or leaving the kernel window as
    the offset varies would flip that point in or out of the fit, producing
    a genuine discontinuity in the log-likelihood that corrupts the
    finite-difference curvature estimate used for ``offsetErr``.

    Parameters
    ----------
    interpolator : `Interpolator`
        Interpolator for the template.
    bad : `numpy.ndarray` of `bool`
        Bad-pixel mask for the template, aligned with its wavelength array.
    wavelength : `numpy.ndarray` of `float`
        Wavelengths (nm) of the points to be interpolated, unshifted.
    minOffset, maxOffset : `float`
        Bounds of the wavelength offset to be searched over (nm).
    halfSize : `int`
        Half-size of the interpolation kernel window (in template samples).

    Returns
    -------
    safe : `numpy.ndarray` of `bool`
        `True` for points that are safe to use at every offset in
        ``[minOffset, maxOffset]``.
    """
    loIndex = interpolator.indices(wavelength - maxOffset)
    hiIndex = interpolator.indices(wavelength - minOffset)
    inDomain = np.isfinite(loIndex) & np.isfinite(hiIndex)
    numTemplate = bad.size
    start = np.clip(np.floor(np.where(inDomain, loIndex, 0)).astype(int) - halfSize, 0, numTemplate)
    stop = np.clip(np.ceil(np.where(inDomain, hiIndex, 0)).astype(int) + halfSize + 1, 0, numTemplate)
    cumBad = np.concatenate([[0], np.cumsum(bad.astype(np.int64))])
    noBadInRange = (cumBad[stop] - cumBad[start]) == 0
    return inDomain & noBadInRange


def replaceFlux(template: PfsSimpleSpectrum, flux: np.ndarray) -> PfsSimpleSpectrum:
    """Return a shallow copy of a template spectrum with a different flux array

    Parameters
    ----------
    template : `PfsSimpleSpectrum`
        Template spectrum to copy; only its ``flux`` is replaced.
    flux : `numpy.ndarray` of `float`
        Replacement flux array, aligned with ``template.wavelength``.

    Returns
    -------
    result : `PfsSimpleSpectrum`
        Copy of ``template`` with ``flux`` replacing the original flux array.
    """
    return PfsSimpleSpectrum(
        template.target, template.wavelength, flux, template.mask, template.flags, template.metadata
    )


def fitWavelengthOffset(
    spectrum: PfsFiberArray,
    targetTemplate: PfsSimpleSpectrum,
    skyTemplate: PfsSimpleSpectrum,
    minWavelength: float,
    maxWavelength: float,
    spectrumMask: list[str],
    targetMask: list[str],
    skyMask: list[str],
    resampleOrder: int,
    targetFluxOrder: int,
    skyFluxOrder: int,
    minOffset: float,
    maxOffset: float,
    priorOffset: float,
    curvatureStepFraction: float,
    curvatureNumPoints: int,
    *,
    computeOffsetErr: bool = True,
    targetInterpolator: Interpolator = None,
    skyInterpolator: Interpolator = None,
    rawTargetFlux: np.ndarray = None,
    atmosphereTransmission: np.ndarray = None,
    pwv: float = None,
    plot: bool = False,
) -> Struct:
    """Fit a wavelength offset between the observed spectrum and two templates

    The observed spectrum is modeled as a linear combination of two
    templates (e.g., a solar continuum/absorption template and a night-sky
    emission template), each with its own flux-matching polynomial, sharing a
    single wavelength offset (since the offset reflects a wavelength
    calibration error common to both).

    Parameters
    ----------
    spectrum : `PfsFiberArray`
        Observed spectrum. Only the ``wavelength``, ``flux``, ``mask``,
        ``variance`` and ``flags`` attributes are used.
    targetTemplate : `PfsSimpleSpectrum`
        Target template spectrum. This should already be LSF-convolved to
        match the observed spectrum.
    skyTemplate : `PfsSimpleSpectrum`
        Sky template spectrum. This should already be LSF-convolved to match
        the observed spectrum.
    minWavelength, maxWavelength : `float`
        Bounds of the wavelength range to use for fitting (nm).
    spectrumMask : `list` of `str`
        Mask planes to use for masking bad pixels in the observed spectrum.
    targetMask : `list` of `str`
        Mask planes to use for masking bad pixels in ``targetTemplate``.
    skyMask : `list` of `str`
        Mask planes to use for masking bad pixels in ``skyTemplate``.
    resampleOrder : `int`
        Order of the resampling kernel to use (1 is linear, >=2 are Lanczos).
    targetFluxOrder : `int`
        Order of the polynomial to fit the flux ratio between the observed
        spectrum and ``targetTemplate``.
    skyFluxOrder : `int`
        Order of the polynomial to fit the flux ratio between the observed
        spectrum and ``skyTemplate``.
    minOffset, maxOffset : `float`
        Bounds of the wavelength offset to search for (nm).
    priorOffset : `float`
        Width (sigma) of the Gaussian prior on the wavelength offset (nm),
        centered on zero offset.
    curvatureStepFraction : `float`
        Fraction of the offset search range (``maxOffset - minOffset``) to use
        as the spacing between points sampled around the maximum when
        estimating the curvature of the log-likelihood (see Notes).
    curvatureNumPoints : `int`
        Number of points (spaced by ``curvatureStepFraction*(maxOffset -
        minOffset)``) to sample around the maximum for the curvature estimate.
    computeOffsetErr : `bool`, optional
        Estimate ``offsetErr`` from the log-likelihood curvature, raising if
        that curvature is non-negative at the maximum? Set `False` to skip
        this (returning ``offsetErr=nan`` unconditionally) when only
        ``logLikelihood`` is needed and a marginal/positive curvature
        shouldn't invalidate an otherwise-valid fit -- e.g., when summing
        ``logLikelihood`` across many (fiber, window) pairs for an outer,
        non-linear fit of a parameter (such as atmospheric PWV) shared across
        the whole exposure, where excluding whichever pairs happen to have
        ill-determined offset uncertainties at a given trial would bias the
        sum toward trial values that happen to leave more pairs well-behaved.
    targetInterpolator, skyInterpolator : `Interpolator`, optional
        Prebuilt interpolators for ``targetTemplate.wavelength`` and
        ``skyTemplate.wavelength``, respectively. Both wavelength grids are
        typically invariant across many calls to this function (e.g., every
        (fiber, window) pair fit during a `measureTwilightOffsets` call), while
        constructing an `Interpolator` is expensive; callers making many such
        calls should build each of these once and pass them in, rather than
        letting this function rebuild them (the default) on every call.
    rawTargetFlux, atmosphereTransmission : `numpy.ndarray`, optional
        Debug-plot-only inputs, aligned with ``targetTemplate.wavelength``:
        the un-attenuated (i.e., before multiplication by the atmospheric
        transmission), LSF-convolved target flux, and the atmospheric
        transmission curve itself. ``targetTemplate.flux`` is their product
        (further LSF-convolved); passing both lets the debug plot below show
        the target (solar) spectrum and the atmosphere as separate lines
        rather than only their combined effect. Unused otherwise.
    pwv : `float`, optional
        Debug-plot-only input: the precipitable water vapor (mm) corresponding
        to ``atmosphereTransmission``. Unused otherwise.
    plot : `bool`, optional
        Plot the best fit and the log-likelihood around its maximum? This is
        for debugging.

    Notes
    -----
    ``interpolateFlux`` uses a truncated (finite-window) Lanczos kernel, which
    is not perfectly shift-invariant: as the offset varies continuously, the
    pixel window used for interpolation shifts by integer steps of the
    template's wavelength sampling, producing tiny ripples in the
    log-likelihood on that length scale. This limits the precision with which
    its curvature can be estimated from finite differences, which is why the
    curvature is instead estimated from a least-squares parabola fit to
    several points around the maximum (see ``curvatureStepFraction`` and
    ``curvatureNumPoints``): this averages over the ripples, rather than
    differencing across them.

    Returns
    -------
    offset : `float`
        The fitted wavelength offset (nm).
    offsetErr : `float`
        The uncertainty in the fitted wavelength offset (nm); NaN if not
        ``computeOffsetErr``, or if the offset is at the edge of the search
        range.
    logLikelihood : `float`
        The maximum log-likelihood of the fit.
    flux : `float`
        The mean flux of the observed spectrum over the fitting window.
    fluxErr : `float`
        The uncertainty in the mean flux of the observed spectrum over the
        fitting window.
    """
    # Compute in double precision throughout: spectrum/template flux and variance are typically
    # stored as float32, and the resulting quantization noise is small in absolute terms but is
    # large enough, relative to the tiny steps used to numerically differentiate the log-likelihood
    # below, to corrupt the curvature (and hence the offset uncertainty) estimate.
    select = (spectrum.wavelength >= minWavelength) & (spectrum.wavelength <= maxWavelength)
    select &= (spectrum.mask & spectrum.flags.get(*spectrumMask)) == 0
    spectrumWavelength = spectrum.wavelength[select]
    spectrumFlux = spectrum.flux[select].astype(float)
    spectrumVariance = spectrum.variance[select].astype(float)
    spectrumMask = spectrum.mask[select]

    flux = np.mean(spectrumFlux) if spectrumFlux.size > 0 else np.nan
    fluxErr = np.sqrt(np.sum(spectrumVariance)) / spectrumFlux.size if spectrumFlux.size > 0 else np.nan

    targetWavelength = targetTemplate.wavelength.astype(float)
    skyWavelength = skyTemplate.wavelength.astype(float)

    # Identify bad template pixels; these are passed through to `Interpolator.interpolateFlux` below
    # (as `fromMask`) so it can exclude them from its interpolation kernel and renormalize over the
    # remaining weight, rather than poisoning the whole output sample. (An earlier version of this
    # code instead set bad samples to NaN and relied on that poisoning a plain floating-point kernel
    # sum, but that makes a single bad template pixel near the edge of the offset search range flip
    # the interpolated flux discretely between a finite value and NaN as the offset crosses the
    # sample's position -- a real jump in the log-likelihood, not just numerical noise, that
    # corrupts the finite-difference curvature estimate used for `offsetErr` below.)
    targetBad = (targetTemplate.mask & targetTemplate.flags.get(*targetMask)) != 0
    targetFlux = targetTemplate.flux.astype(float)
    skyBad = (skyTemplate.mask & skyTemplate.flags.get(*skyMask)) != 0
    skyFlux = skyTemplate.flux.astype(float)

    # The two templates are typically stored in very different absolute flux units (e.g., a solar
    # spectrum in physical flux units vs. a sky-emission template many orders of magnitude fainter),
    # so their design matrix columns can differ in scale enormously. Left unscaled, this drives the
    # normal-equations matrix `chi` (below) to a condition number well past double precision's
    # useful range, corrupting both the fit and the finite-difference curvature estimate used for
    # `offsetErr`. Rescaling each template to order-unity flux fixes the conditioning without
    # changing the fit result: the linear flux-scaling coefficients solved for below simply absorb
    # the rescaling. We use the RMS flux within the fitting window rather than the median: the sky
    # template is emission lines on a zero background, so most samples are zero/near-zero and the
    # median would be dominated by that background instead of reflecting the lines' amplitude.
    targetWindow = (targetWavelength >= minWavelength) & (targetWavelength <= maxWavelength) & ~targetBad
    skyWindow = (skyWavelength >= minWavelength) & (skyWavelength <= maxWavelength) & ~skyBad
    targetScale = np.sqrt(np.mean(targetFlux[targetWindow] ** 2)) if np.any(targetWindow) else np.nan
    skyScale = np.sqrt(np.mean(skyFlux[skyWindow] ** 2)) if np.any(skyWindow) else np.nan
    if not np.isfinite(targetScale) or targetScale == 0:
        targetScale = 1.0
    if not np.isfinite(skyScale) or skyScale == 0:
        skyScale = 1.0
    targetFlux = targetFlux / targetScale
    skyFlux = skyFlux / skyScale

    # Constructing the Interpolator is much more expensive than evaluating it (the templates are
    # high-resolution spectra with ~1e6 points), so build them once here (unless the caller already
    # built and passed one in, e.g. to share across many calls sharing the same wavelength grids) and
    # reuse them for every evaluation of the log-likelihood below (of which there are many: both the
    # offset optimizer and the curvature estimate call it repeatedly), rather than rebuilding them on
    # every evaluation.
    if targetInterpolator is None:
        targetInterpolator = Interpolator(targetWavelength)
    if skyInterpolator is None:
        skyInterpolator = Interpolator(skyWavelength)

    # Permanently exclude points whose interpolation kernel window could ever include a masked
    # template sample (or run outside the template's domain) for some offset in the search range;
    # see `safeInterpolationMask` for why this must be fixed once here rather than recomputed at
    # each trial offset.
    kernelHalfSize = 1 if resampleOrder <= 1 else resampleOrder
    targetSafe = safeInterpolationMask(
        targetInterpolator, targetBad, spectrumWavelength, minOffset, maxOffset, kernelHalfSize
    )
    skySafe = safeInterpolationMask(
        skyInterpolator, skyBad, spectrumWavelength, minOffset, maxOffset, kernelHalfSize
    )
    safe = targetSafe & skySafe
    spectrumWavelength = spectrumWavelength[safe]
    spectrumFlux = spectrumFlux[safe]
    spectrumVariance = spectrumVariance[safe]

    def calculateLogLikelihood(offset):
        """Calculate the log-likelihood of the fit for a given wavelength offset

        Parameters
        ----------
        offset : `float`
            Wavelength offset (nm).

        Returns
        -------
        logLikelihood : `float`
            The log-likelihood of the fit.
        """
        # A positive offset means the observed spectrum's features are redshifted relative to the
        # templates' rest wavelengths, so we look up the templates at the corresponding bluer
        # wavelength. Both templates share the same offset: it reflects a wavelength calibration
        # error common to both, not a property of either source.
        shiftedTargetFlux = targetInterpolator.interpolateFlux(
            targetFlux, spectrumWavelength - offset, fill=np.nan, order=resampleOrder, fromMask=targetBad
        )
        shiftedSkyFlux = skyInterpolator.interpolateFlux(
            skyFlux, spectrumWavelength - offset, fill=np.nan, order=resampleOrder, fromMask=skyBad
        )
        good = np.isfinite(shiftedTargetFlux) & np.isfinite(shiftedSkyFlux)
        if not np.any(good):
            return -np.inf

        # Fit the flux ratio between the observed spectrum and each template as a polynomial (with
        # its own order), linearly combine the two templates, and calculate the profile
        # log-likelihood of the fit (linear parameters marginalized out).
        normWavelength = 2 * (spectrumWavelength[good] - minWavelength) / (maxWavelength - minWavelength) - 1
        targetBasis = np.polynomial.chebyshev.chebvander(normWavelength, targetFluxOrder)
        skyBasis = np.polynomial.chebyshev.chebvander(normWavelength, skyFluxOrder)
        design = np.hstack(
            [
                shiftedTargetFlux[good][:, np.newaxis] * targetBasis,
                shiftedSkyFlux[good][:, np.newaxis] * skyBasis,
            ]
        )
        weight = 1.0 / spectrumVariance[good]
        phi = design.T @ (weight * spectrumFlux[good])
        chi = design.T @ (weight[:, np.newaxis] * design)
        # Ridge-regularize: if a component contributes ~0 signal in this window, chi is
        # near-singular, and np.linalg.lstsq's automatic rank threshold flips in/out discretely as
        # offset varies infinitesimally, injecting jumps into the log-likelihood that corrupt the
        # finite-difference curvature (offsetErr) estimate below. A small relative Tikhonov term
        # keeps chi invertible and the log-likelihood smooth without measurably biasing fits where
        # all components are well constrained.
        chi += 1.0e-8 * np.diag(np.diag(chi))
        coeff = np.linalg.solve(chi, phi)
        logLikelihood = 0.5 * (phi @ coeff)
        logLikelihood -= 0.5 * (offset / priorOffset) ** 2  # Gaussian prior centered on zero offset

        return logLikelihood

    # Maximize the log-likelihood
    result = minimize_scalar(
        lambda offset: -calculateLogLikelihood(offset), bounds=(minOffset, maxOffset), method="bounded"
    )

    offset = result.x
    logLikelihood = -result.fun

    if not np.isfinite(logLikelihood):
        # The bounded optimizer can "succeed" trivially even when the objective is -inf across the
        # entire search range (e.g., no valid/unmasked data points anywhere in this window for this
        # fiber). Raise so this (fiber, window) pair is excluded the same way any other fit failure
        # is, instead of contributing -inf to a sum over many pairs (e.g. the outer PWV objective),
        # which would make every trial equally (and uninformatively) bad.
        raise RuntimeError(f"No valid data for fitting (offset={offset}): logLikelihood is not finite")

    if plot:
        import matplotlib.pyplot as plt

        shiftedTargetFlux = targetInterpolator.interpolateFlux(
            targetFlux, spectrumWavelength - offset, fill=np.nan, order=resampleOrder, fromMask=targetBad
        )
        shiftedSkyFlux = skyInterpolator.interpolateFlux(
            skyFlux, spectrumWavelength - offset, fill=np.nan, order=resampleOrder, fromMask=skyBad
        )
        good = np.isfinite(shiftedTargetFlux) & np.isfinite(shiftedSkyFlux)
        normWavelength = 2 * (spectrumWavelength[good] - minWavelength) / (maxWavelength - minWavelength) - 1
        targetBasis = np.polynomial.chebyshev.chebvander(normWavelength, targetFluxOrder)
        skyBasis = np.polynomial.chebyshev.chebvander(normWavelength, skyFluxOrder)
        design = np.hstack(
            [
                shiftedTargetFlux[good][:, np.newaxis] * targetBasis,
                shiftedSkyFlux[good][:, np.newaxis] * skyBasis,
            ]
        )
        weight = 1.0 / spectrumVariance[good]
        phi = design.T @ (weight * spectrumFlux[good])
        chi = design.T @ (weight[:, np.newaxis] * design)
        chi += 1.0e-8 * np.diag(np.diag(chi))
        coeff = np.linalg.solve(chi, phi)
        targetCoeff = coeff[: targetFluxOrder + 1]
        skyCoeff = coeff[targetFluxOrder + 1 :]
        skyModel = (shiftedSkyFlux[good][:, np.newaxis] * skyBasis) @ skyCoeff
        model = (shiftedTargetFlux[good][:, np.newaxis] * targetBasis) @ targetCoeff + skyModel

        fig, ax = plt.subplots()
        ax.errorbar(
            spectrumWavelength[good],
            spectrumFlux[good],
            yerr=np.sqrt(spectrumVariance[good]),
            fmt="k.",
            label="Observed",
            alpha=0.5,
        )
        if rawTargetFlux is not None:
            # Same fitted targetCoeff, applied to the un-attenuated target flux instead of the
            # attenuated one used in the fit above: shows what the target's contribution to the
            # model would look like without the atmosphere, so its difference from the model below
            # is (approximately) the atmosphere's effect.
            shiftedRawTargetFlux = targetInterpolator.interpolateFlux(
                rawTargetFlux / targetScale,
                spectrumWavelength - offset,
                fill=np.nan,
                order=resampleOrder,
                fromMask=targetBad,
            )
            targetOnlyModel = (shiftedRawTargetFlux[good][:, np.newaxis] * targetBasis) @ targetCoeff
            ax.plot(spectrumWavelength[good], targetOnlyModel, "b--", label="Target (solar) spectrum")
        ax.plot(spectrumWavelength[good], skyModel, "g--", label="Sky spectrum")
        ax.plot(spectrumWavelength[good], model, "r-", label="Best-fit model")
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel("Flux")
        handles, labels = ax.get_legend_handles_labels()
        if atmosphereTransmission is not None:
            shiftedTransmission = targetInterpolator.interpolateFlux(
                atmosphereTransmission,
                spectrumWavelength - offset,
                fill=np.nan,
                order=resampleOrder,
            )
            atmAx = ax.twinx()
            (atmLine,) = atmAx.plot(
                spectrumWavelength[good],
                shiftedTransmission[good],
                "m-.",
                label=f"Atmosphere (PWV={pwv:.1f} mm)" if pwv is not None else "Atmosphere",
            )
            atmAx.set_ylabel("Atmospheric transmission")
            atmAx.set_ylim(0, 1.05)
            handles.append(atmLine)
            labels.append(atmLine.get_label())
        ax.legend(handles, labels)
        ax.set_title(f"Centroiding fit: offset={offset:.3f} nm ({'SUCCESS' if result.success else 'FAILED'})")
        plt.show()

    if not result.success:
        raise RuntimeError(f"Failed to maximize log-likelihood: {result}")

    # A maximum at the edge of the search range is not a real maximum: the error is undefined, so the
    # measurement is flagged.
    atBound = min(offset - minOffset, maxOffset - offset) < 0.01 * (maxOffset - minOffset)

    if computeOffsetErr and not atBound:
        # Estimate the offset uncertainty from the curvature of the log-likelihood at its maximum, by
        # fitting a parabola (least squares) to several points spanning a modest range around the
        # maximum, rather than differencing the function at just two or three points (e.g., via
        # ``scipy.differentiate.hessian``). ``interpolateFlux``'s kernel window shifts by integer steps
        # of the template's wavelength sampling as the offset varies continuously (see Notes), producing
        # small-scale ripples in the log-likelihood; a finite-difference estimate is sensitive to exactly
        # these ripples; and an adaptive step-growth strategy intended to average over them can grow the
        # step so far that it leaves the locally-quadratic region around the peak altogether, sometimes
        # returning a wrong-signed curvature. A least-squares parabola fit over several points instead
        # averages over the ripples directly, and -- since it only ever evaluates the fixed set of points
        # below -- can't run away like an adaptive algorithm can.
        curvatureStep = curvatureStepFraction * (maxOffset - minOffset)
        curvatureRelOffset = curvatureStep * np.linspace(
            -(curvatureNumPoints - 1) / 2, (curvatureNumPoints - 1) / 2, curvatureNumPoints
        )
        curvatureOffset = np.clip(offset + curvatureRelOffset, minOffset, maxOffset)
        curvatureLogLikelihood = np.array([calculateLogLikelihood(oo) for oo in curvatureOffset])
        quadratic = np.polyfit(curvatureOffset - offset, curvatureLogLikelihood, 2)
        curvature = 2 * quadratic[0]

        if plot:
            import matplotlib.pyplot as plt

            offsetArray = np.linspace(minOffset, maxOffset, 100)
            plt.plot(offsetArray, [calculateLogLikelihood(oo) for oo in offsetArray])
            plt.plot(curvatureOffset, curvatureLogLikelihood, "o")
            plt.axvline(offset, color="k", ls="--")
            plt.xlabel("Wavelength Offset (nm)")
            plt.ylabel("Log-Likelihood")
            plt.title(f"Centroiding fit: offset={offset:.3f} nm, curvature={curvature:.3e}")
            plt.show()

        if not curvature < 0:
            raise RuntimeError(
                f"Log-likelihood curvature is non-negative at its maximum (offset={offset}): {curvature}"
            )
        offsetErr = np.sqrt(-1.0 / curvature)
    else:
        offsetErr = np.nan

    return Struct(offset=offset, offsetErr=offsetErr, logLikelihood=logLikelihood, flux=flux, fluxErr=fluxErr)


def _makeLsf(
    spectra: PfsFiberArraySet,
    fiberId: np.ndarray,
    lsfWidth: dict[str, float],
) -> LsfDict:
    """Construct a Gaussian LSF for each fiber

    Parameters
    ----------
    spectra : `PfsFiberArraySet`
        Spectra to be measured.
    fiberId : `numpy.ndarray` of `int`
        Fibers to be measured.
    lsfWidth : `dict` [`str`: `float`]
        Gaussian LSF sigma (nm), indexed by arm.

    Returns
    -------
    lsf : `LsfDict`
        Line-spread functions, indexed by fiberId.
    """
    arm = getattr(spectra.identity, "arm", None)
    if arm not in lsfWidth:
        raise RuntimeError(f"No LSF width for arm={arm}: please provide an LSF")
    width = lsfWidth[arm]
    result = {}
    for ff in fiberId:
        wavelength = spectra.wavelength[spectra.fiberId == ff][0]
        dispersion = np.abs(np.nanmedian(np.diff(wavelength)))  # nm/pix
        result[ff] = GaussianLsf(spectra.length, width / dispersion)
    return LsfDict(result)


def measureTwilightOffsets(
    spectra: PfsFiberArraySet,
    config: Optional[MeasureTwilightOffsetsConfig] = None,
    *,
    fiberId: Optional[Iterable[int]] = None,
    lsf: Optional[LsfDict] = None,
    zenithDistance: Optional[float] = None,
    plot: bool = False,
) -> Struct:
    """Measure wavelength offsets from twilight spectra

    Each fiber's spectrum is fit in each wavelength window (see
    `fitWavelengthOffset`) by a solar template (LSF-convolved here, after
    multiplication by the atmospheric transmission if ``zenithDistance`` is
    provided) plus a night-sky emission template, with a common wavelength
    offset.

    For example::

        pfsArm = butler.get("pfsArm", visit=visit, arm="r", spectrograph=1)
        offsets = measureTwilightOffsets(pfsArm)
        print(np.nanmedian(offsets.offset, axis=1))  # Per-fiber offset (nm)

    Parameters
    ----------
    spectra : `PfsFiberArraySet`
        Twilight spectra (e.g., a ``pfsArm``).
    config : `MeasureTwilightOffsetsConfig`, optional
        Configuration. Defaults to the default configuration.
    fiberId : iterable of `int`, optional
        Fibers to measure. Defaults to all fibers in ``spectra``.
    lsf : `LsfDict`, optional
        Line-spread functions of the spectra, indexed by fiberId. Defaults to
        a Gaussian with the width in ``config.lsfWidth`` for the arm.
    zenithDistance : `float`, optional
        Zenith distance (degrees) of the observation, for applying the
        atmospheric transmission to the solar template. From a ``VisitInfo``,
        this is ``90 - visitInfo.boresightAzAlt.getLatitude().asDegrees()``.
        If not provided, no atmospheric transmission is applied.
    plot : `bool`, optional
        Plot each fit? This is for debugging.

    Returns
    -------
    fiberId : `numpy.ndarray` of `int`, shape ``(numFibers,)``
        Fiber identifiers.
    wavelength : `numpy.ndarray` of `float`, shape ``(numWindows,)``
        Central wavelength of each window (nm).
    halfWidth : `numpy.ndarray` of `float`, shape ``(numWindows,)``
        Half-width of each window (nm).
    offset : `numpy.ndarray` of `float`, shape ``(numFibers, numWindows)``
        Wavelength offset (nm): positive means the features in the spectrum
        are at redder wavelengths than in the templates. NaN where the fit
        failed.
    offsetErr : `numpy.ndarray` of `float`, shape ``(numFibers, numWindows)``
        Uncertainty in the wavelength offset (nm). NaN where the fit failed or
        the offset is at the edge of the search range.
    logLikelihood : `numpy.ndarray` of `float`, shape ``(numFibers, numWindows)``
        Maximum log-likelihood of each fit.
    flux, fluxErr : `numpy.ndarray` of `float`, shape ``(numFibers, numWindows)``
        Mean flux in the window, and its uncertainty.
    """
    if config is None:
        config = MeasureTwilightOffsetsConfig()
    config.validate()

    fiberId = np.array(sorted(spectra.fiberId if fiberId is None else fiberId), dtype=int)
    missing = set(fiberId) - set(spectra.fiberId)
    if missing:
        raise RuntimeError(f"fiberIds not present in spectra: {sorted(missing)}")
    index = {ff: ii for ii, ff in enumerate(spectra.fiberId)}

    minWavelength = np.nanmin(spectra.wavelength)
    maxWavelength = np.nanmax(spectra.wavelength)
    windows = [
        (center, halfWidth)
        for center, halfWidth in zip(config.wavelength, config.halfWidth)
        if center - halfWidth >= minWavelength and center + halfWidth <= maxWavelength
    ]
    numFibers = len(fiberId)
    numWindows = len(windows)
    _LOG.debug("Fitting %d fibers x %d windows", numFibers, numWindows)

    solar = loadSolarTemplate(config.solarTemplate)
    sky = loadSkyTemplate(config.skyTemplate)
    solarInterpolator = Interpolator(solar.wavelength.astype(float))
    skyInterpolator = Interpolator(sky.wavelength.astype(float))

    transmission = None
    solarFlux = solar.flux
    if zenithDistance is not None:
        atmosphere = loadAtmosphere(config.atmosphere)
        transmission = atmosphere(zenithDistance, config.pwv, solar.wavelength)
        solarFlux = solarFlux * transmission

    # Convolve the solar template with each fiber's LSF, expressed on the template's wavelength grid.
    # Fibers with (to within lsfWidthRelTol) the same LSF width share a single convolution.
    if lsf is None:
        lsf = _makeLsf(spectra, fiberId, config.lsfWidth)
    convolved = {}  # Convolved solar flux, indexed by width key
    rawConvolved = {}  # Convolved solar flux without the atmosphere, for plotting
    solarTemplateByFiber = {}
    rawFluxByFiber = {}
    for ff in fiberId:
        warped = lsf[ff].warp(spectra.wavelength[index[ff]], solar.wavelength)
        width = getattr(warped, "width", None)
        if width is None or config.lsfWidthRelTol <= 0:
            key = ("fiber", ff)
        else:
            key = round(np.log(width) / np.log1p(config.lsfWidthRelTol))
        if key not in convolved:
            convolved[key] = warped.convolve(solarFlux)
            if plot and transmission is not None:
                rawConvolved[key] = warped.convolve(solar.flux)
        solarTemplateByFiber[ff] = replaceFlux(solar, convolved[key])
        rawFluxByFiber[ff] = rawConvolved.get(key)
    _LOG.debug("Convolved the solar template %d times for %d fibers", len(convolved), numFibers)

    offset = np.full((numFibers, numWindows), np.nan)
    offsetErr = np.full((numFibers, numWindows), np.nan)
    logLikelihood = np.full((numFibers, numWindows), np.nan)
    flux = np.full((numFibers, numWindows), np.nan)
    fluxErr = np.full((numFibers, numWindows), np.nan)
    for ii, ff in enumerate(fiberId):
        jj = index[ff]
        spectrum = Struct(
            wavelength=spectra.wavelength[jj],
            flux=spectra.flux[jj],
            mask=spectra.mask[jj],
            variance=spectra.variance[jj],
            flags=spectra.flags,
        )
        for kk, (center, halfWidth) in enumerate(windows):
            try:
                result = fitWavelengthOffset(
                    spectrum,
                    solarTemplateByFiber[ff],
                    sky,
                    center - halfWidth,
                    center + halfWidth,
                    list(config.mask),
                    list(config.solarMask),
                    list(config.skyMask),
                    config.resampleOrder,
                    config.solarFluxOrder,
                    config.skyFluxOrder,
                    -config.maxOffset,
                    config.maxOffset,
                    config.priorOffset,
                    config.curvatureStepFraction,
                    config.curvatureNumPoints,
                    targetInterpolator=solarInterpolator,
                    skyInterpolator=skyInterpolator,
                    rawTargetFlux=rawFluxByFiber[ff],
                    atmosphereTransmission=transmission,
                    pwv=config.pwv if transmission is not None else None,
                    plot=plot,
                )
            except RuntimeError as exc:
                _LOG.debug("Fit failed for fiberId=%d, wavelength=%f: %s", ff, center, exc)
                continue
            offset[ii, kk] = result.offset
            offsetErr[ii, kk] = result.offsetErr
            logLikelihood[ii, kk] = result.logLikelihood
            flux[ii, kk] = result.flux
            fluxErr[ii, kk] = result.fluxErr

    _LOG.info(
        "Measured %d/%d twilight wavelength offsets",
        np.isfinite(offsetErr).sum(),
        numFibers * numWindows,
    )
    return Struct(
        fiberId=fiberId,
        wavelength=np.array([center for center, _ in windows], dtype=float),
        halfWidth=np.array([halfWidth for _, halfWidth in windows], dtype=float),
        offset=offset,
        offsetErr=offsetErr,
        logLikelihood=logLikelihood,
        flux=flux,
        fluxErr=fluxErr,
    )
