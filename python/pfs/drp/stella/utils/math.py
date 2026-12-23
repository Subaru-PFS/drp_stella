import dataclasses
from types import SimpleNamespace
from typing import Union
import numpy as np
from numpy.typing import ArrayLike
import scipy.optimize
from scipy.ndimage import convolve1d
from scipy.signal import savgol_coeffs

__all__ = ("robustRms", "binnedRobustRms", "calculateSoftening", "fitStraightLine", "ChisqList",
           "savgol_filter")


def robustRms(array: ArrayLike, nanSafe=False) -> float:
    """Calculate a robust RMS of the array using the inter-quartile range

    Uses the standard conversion of IQR to RMS for a Gaussian.

    Parameters
    ----------
    array : `numpy.ndarray`
        Array for which to calculate RMS.
    nanSafe : `bool`, optional
        If `True`, ignore NaN values in the array.

    Returns
    -------
    rms : `float`
        Robust RMS.
    """
    if nanSafe:
        array = np.asarray(array)
        array = array[np.isfinite(array)]
    if array.size == 0:
        return np.nan
    lq, uq = np.percentile(array, (25.0, 75.0))
    return 0.741 * (uq - lq)


def binnedRobustRms(xx: ArrayLike, values: ArrayLike, bins: ArrayLike) -> np.ndarray:
    """Calculate the robust RMS of the values in each bin of xx

    Equivalent to ``scipy.stats.binned_statistic(xx, values, robustRms,
    bins)[0]`` (including the treatment of the last bin edge, empty bins and
    NaNs), but without calling a python function for each bin.  The one
    difference:  a bin containing an infinite value gives NaN here, while
    ``robustRms`` can give a finite value if the infinity doesn't reach the
    quartiles.

    Parameters
    ----------
    xx : `numpy.ndarray`
        Positions of the values, used for binning.
    values : `numpy.ndarray`
        Values for which to calculate the robust RMS in each bin.
    bins : `numpy.ndarray`
        Monotonically increasing bin edges.

    Returns
    -------
    rms : `numpy.ndarray`
        Robust RMS of the values in each bin (``len(bins) - 1``);  NaN for
        empty bins, and for bins containing non-finite values.
    """
    xx = np.asarray(xx)
    values = np.asarray(values, dtype=float)
    bins = np.asarray(bins)
    numBins = len(bins) - 1

    index = np.digitize(xx, bins) - 1
    index[xx == bins[-1]] = numBins - 1  # as binned_statistic:  the last bin includes its right edge
    inRange = (index >= 0) & (index < numBins)
    index = index[inRange]
    values = values[inRange]

    order = np.lexsort((values, index))  # sort by bin, and by value within each bin
    index = index[order]
    values = values[order]

    counts = np.bincount(index, minlength=numBins)
    numBad = np.bincount(index, weights=~np.isfinite(values), minlength=numBins)
    start = np.concatenate(([0], np.cumsum(counts)[:-1]))

    rms = np.full(numBins, np.nan)
    use = (counts > 0) & (numBad == 0)
    nn = counts[use]
    first = start[use]

    def quantile(qq):
        """The qq-quantile of each bin, interpolated exactly as np.percentile does"""
        pos = (nn - 1)*qq
        lo = np.floor(pos).astype(int)
        hi = np.minimum(lo + 1, nn - 1)
        frac = pos - lo
        low = values[first + lo]
        high = values[first + hi]
        diff = high - low
        return np.where(frac >= 0.5, high - diff*(1 - frac), low + diff*frac)   # as numpy's _lerp

    rms[use] = 0.741*(quantile(0.75) - quantile(0.25))
    return rms


def calculateSoftening(
    residuals: ArrayLike,
    errors: ArrayLike,
    dof: float | None = None,
    maxSoften: float | None = None,
) -> float:
    """Calculate the systematic error that softens chi^2/dof to unity

    We solve for the systematic error, ``soften``, that, when added in
    quadrature to the measurement errors, yields chi^2/dof = 1:

        sum(residuals^2/(errors^2 + soften^2)) = dof

    This provides a measure of the systematic error in a set of
    measurements, unlike the weighted RMS, which can be dominated by the
    measurement errors of the most precise points.

    Parameters
    ----------
    residuals : array_like
        Residual values.
    errors : array_like
        Measurement errors, in the same units as ``residuals``.
    dof : `float`, optional
        Number of degrees of freedom. Defaults to the number of residuals.
    maxSoften : `float`, optional
        Maximum softening value to consider; if the required softening is
        larger, NaN is returned. Defaults to the value that guarantees a
        solution, ``sqrt(sum(residuals^2)/dof)``.

    Returns
    -------
    soften : `float`
        Systematic error to add in quadrature to the measurement errors, in
        the same units as ``residuals``. Zero if chi^2/dof <= 1 without
        softening; NaN if there are no residuals, no degrees of freedom, or
        the required softening exceeds ``maxSoften``.
    """
    residuals2 = np.asarray(residuals, dtype=float) ** 2
    errors2 = np.asarray(errors, dtype=float) ** 2
    if dof is None:
        dof = residuals2.size
    if residuals2.size == 0 or dof <= 0:
        return np.nan
    if maxSoften is None:
        # Using soften^2 = sum(residuals^2)/dof gives chi^2/dof <= 1
        maxSoften = np.sqrt(np.sum(residuals2) / dof)

    def softenChi2(soften: float) -> float:
        """Return chi^2/dof - 1 for a softening, for bisection"""
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.sum(residuals2 / (soften**2 + errors2)) / dof - 1

    if softenChi2(0.0) <= 0:
        return 0.0
    if softenChi2(maxSoften) > 0:
        return np.nan
    return scipy.optimize.bisect(softenChi2, 0.0, maxSoften)


def fitStraightLine(xx: np.ndarray, yy: np.ndarray) -> SimpleNamespace:
    """Fit a straight line, y = slope*x + intercept

    Parameters
    ----------
    xx : `numpy.ndarray` of `float`, size ``N``
        Ordinate.
    yy : `numpy.ndarray` of `float`, size ``N``
        Co-ordinate.

    Returns
    -------
    slope : `float`
        Slope of line.
    intercept : `float`
        Intercept of line.
    xMean : `float`
        Mean of x values.
    yMean : `float`
        Mean of y values.
    """
    xMean = xx.mean()
    yMean = yy.mean()
    dx = xx - xMean
    dy = yy - yMean
    xySum = np.sum(dx * dy)
    xxSum = np.sum(dx**2)
    slope = xySum / xxSum
    intercept = yMean - slope * xMean
    return SimpleNamespace(slope=slope, intercept=intercept, xMean=xMean, yMean=yMean)


@dataclasses.dataclass
class ChisqList:
    """List of chi^2 for various models compared to a common observed data.

    Parameters
    ----------
    chisq : `np.ndarray` of `float`
        chi^2.
    dof : int
        degree of freedom.
    """

    chisq: np.ndarray
    dof: int

    def toProbability(self, *, prior: Union[ArrayLike, None] = None) -> np.ndarray:
        """Convert ``self.chisq`` to probability distribution

        Parameters
        ----------
        prior : `np.ndarray` of `float`, optional
            Prior probability distribution. If this is not given,
            the uniform distribution is assumed.

        Returns
        -------
        pdf : `np.ndarray` of `float`
            ``pdf[i]`` is the probability that the i-th model is the truth.
        """
        minchisq = np.min(self.chisq)
        if minchisq == np.inf:
            # The condition implies that all elements of `chisq[]`
            # are equal to each other, being `inf`.
            # We assume the likelihood uniformly distributed in this case.
            prob = np.ones(shape=self.chisq.shape, dtype=float)
        else:
            # We compute not `exp(-chisq/2)` but `exp((minchisq - chisq)/2)`
            # to avoid underflow.
            delta_chisq = self.chisq - minchisq
            prob = np.exp(delta_chisq / (-2.0))

        if prior is not None:
            prob *= prior
        return prob / np.sum(prob)


def savgol_filter(x, window_length, polyorder, deriv=0, delta=1.0,
                  axis=-1, mode='interp', cval=0.0, xerr=None):
    """ Apply a Savitzky-Golay filter to an array, including an error estimate
    Options as for scipy.signal.savgol_filter, with the extension:

    xerr: `np.ndarray` of `float`
       Errors in x, or `None`.  Taken to be independent

    Returns
    -------
       `np.ndarray` of `float` (if xerr is None)
          the filtered values of x
       (`np.ndarray` of `float`, `np.ndarray` of `float`) (if xerr is not None)
         the filtered values of x and the errors in those values
    """

    if mode not in ["mirror", "constant", "nearest", "interp", "wrap"]:
        raise ValueError("mode must be 'mirror', 'constant', 'nearest' "
                         "'wrap' or 'interp'.")

    x = np.asarray(x)
    # Ensure that x is either single or double precision floating point.
    if x.dtype != np.float64 and x.dtype != np.float32:
        x = x.astype(np.float64)

    coeffs = savgol_coeffs(window_length, polyorder, deriv=deriv, delta=delta)

    if mode == "interp":
        # Do not pad.  Instead, for the elements within `window_length // 2`
        # of the ends of the sequence, use the polynomial that is fitted to
        # the last `window_length` elements.
        from scipy.signal._savitzky_golay import _fit_edges_polyfit  # N.b. importing internal function

        y = convolve1d(x, coeffs, axis=axis, mode="constant")
        _fit_edges_polyfit(x, window_length, polyorder, deriv, delta, axis, y)

        if xerr is not None:
            yerr = np.sqrt(convolve1d(xerr**2, coeffs**2, axis=axis, mode="constant"))
            _fit_edges_polyfit(x, window_length, polyorder, deriv, delta, axis, yerr)
    else:
        # Any mode other than 'interp' is passed on to ndimage.convolve1d.
        y = convolve1d(x, coeffs, axis=axis, mode=mode, cval=cval)
        if xerr is not None:
            yerr = np.sqrt(convolve1d(xerr**2, coeffs**2, axis=axis, mode=mode, cval=cval))

    return y if xerr is None else (y, yerr)
