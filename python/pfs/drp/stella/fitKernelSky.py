from typing import Dict, Optional

import numpy as np
import scipy.sparse as sp
from scipy.interpolate import BSpline
from scipy.ndimage import minimum_filter1d
from scipy.sparse.linalg import spsolve

from lsst.pex.config import Config, Field, ListField, DictField
from lsst.pipe.base import Task, Struct

from pfs.datamodel import PfsConfig, PfsFiberArraySet
from .focalPlaneFunction import (KernelOversampledSpline, bandedSelectedInverse, kernelDesign, kernelTap,
                                 lineThroughputFactor, segmentEdges)
from .subtractSky1d import subtractSky1d

__all__ = ("FitKernelSkyModelConfig", "FitKernelSkyModelTask", "readFiberKernels", "subtractKernelSky")


def robustMean(values, nSigma=5.0, maxIter=5):
    """The mean of the finite values after rejecting gross outliers (beyond nSigma robust sigma about the
    median, iterated):  robust in the estimation, but a mean, as sums over fibers see means"""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    keep = np.ones(len(values), dtype=bool)
    for _ in range(maxIter):
        median = np.median(values[keep])
        sigma = 1.4826*np.median(np.abs(values[keep] - median))
        new = np.abs(values - median) < nSigma*sigma if sigma > 0 else np.ones(len(values), dtype=bool)
        if np.array_equal(new, keep):
            break
        keep = new
    return np.mean(values[keep])


class FiberKernels(dict):
    """Each fiber's kernel, indexed by fiberId, with the kernels' form:
    ``segments`` 0 for polynomial terms in the wavelength coordinate, or the
    number of segments (`kernelTap`);  ``wavelengthCoord`` ``(lambda0, halfWidth)``
    (nm) if the kernels' wavelength coordinate is fixed, ``t = (lambda - lambda0)/halfWidth``
    for every fiber, else `None` (each fiber's own, from the model);
    ``lineThroughput`` each fiber's line-throughput coefficients (`lineThroughputFactor`), by fiberId, with
    ``lineThroughputWindow`` and ``lineThroughputPercentile``"""
    def __init__(self, *args, segments=0, wavelengthCoord=None, lineThroughput=None, lineThroughputWindow=41,
                 lineThroughputPercentile=20.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.lineThroughput = dict(lineThroughput or {})
        self.lineThroughputWindow = int(lineThroughputWindow)
        self.lineThroughputPercentile = float(lineThroughputPercentile)
        self.wavelengthCoord = None if wavelengthCoord is None else tuple(float(xx) for xx in wavelengthCoord)
        if isinstance(segments, dict):
            self.segments = dict(segments)
        else:
            self.segments = int(segments) if np.ndim(segments) == 0 else tuple(float(ee) for ee in segments)


def readFiberKernels(filename: str) -> Dict[int, np.ndarray]:
    """Read each fiber's line-profile kernel

    This is a prototype format (the analysis' ``kernels_*.npz``): ``fiberId``
    and one or more ``kernel_*`` arrays of shape ``(numFibers, 1 + order, 2H + 1)``,
    the kernel's constant part and its coefficients of the wavelength
    coordinate's powers (order 1:  linear), which are combined by their median. It is to become a calibration
    product. Optionally ``lineThroughput`` (``(numFibers, D)``, NaN where not measured), each fiber's line
    throughput relative to its continuum (`lineThroughputFactor`), with ``lineThroughputWindow`` and
    ``lineThroughputPercentile``.

    Parameters
    ----------
    filename : `str`
        Name of the file.

    Returns
    -------
    kernels : `dict` [`int`: `numpy.ndarray`]
        Each fiber's kernel, shape ``(2, 2H + 1)``, normalised to unit sum at
        every wavelength.
    """
    data = np.load(filename)
    kernels = np.nanmedian(np.array([data[kk] for kk in data.files if kk.startswith("kernel_")]), axis=0)
    segments = int(data["segments"]) if "segments" in data.files else 0
    if "segmentEdges" in data.files:            # unequal segments:  their interior edges
        segments = tuple(float(ee) for ee in data["segmentEdges"])
    if "segmentMapEdges" in data.files:         # rows by wavelength intervals (e.g. per line family)
        segments = dict(edges=data["segmentMapEdges"], rows=data["segmentMapRows"])
    # rows at wavelength nodes (nm), interpolated linearly between them
    if "segmentNodes" in data.files:
        segments = dict(nodes=data["segmentNodes"])
    lineThroughput = {}
    if "lineThroughput" in data.files:
        lineThroughput = {int(ff): cc for ff, cc in zip(data["fiberId"], data["lineThroughput"])
                          if np.all(np.isfinite(cc))}
    result = FiberKernels(segments=segments,
                          wavelengthCoord=(data["wavelengthCoord"]
                                           if "wavelengthCoord" in data.files else None),
                          lineThroughput=lineThroughput,
                          lineThroughputWindow=(int(data["lineThroughputWindow"])
                                                if "lineThroughputWindow" in data.files else 41),
                          lineThroughputPercentile=(float(data["lineThroughputPercentile"])
                                                    if "lineThroughputPercentile" in data.files else 20.0))
    numRejected = 0
    for fiberId, kernel in zip(data["fiberId"], kernels):
        norm = np.sum(kernel[0])
        if not np.all(np.isfinite(kernel[0])) or not 0.5 < norm < 1.5:
            numRejected += 1
            continue
        kernel = kernel/norm
        if segmentEdges(segments) is not None:   # a segment without a kernel gets the others' mean
            finite = np.all(np.isfinite(kernel), axis=1)
            kernel[~finite] = np.mean(kernel[finite], axis=0)
            kernel /= np.sum(kernel, axis=1)[:, None]
        else:
            for qq in range(1, kernel.shape[0]):     # the wavelength terms, if any are missing
                if not np.all(np.isfinite(kernel[qq])):
                    kernel[qq] = 0.0
                # each wavelength term sums to zero (its sum taken out along the constant part's
                # shape), so the kernel sums to 1 at every wavelength:  it moves flux, but a colour
                # term belongs to the fiber norms
                kernel[qq] -= np.sum(kernel[qq])*kernel[0]
        result[int(fiberId)] = kernel
    if numRejected > 0:
        import lsst.log
        lsst.log.Log.getLogger("pfs.drp.stella.fitKernelSky").warning(
            "%d fibers in %s have no usable kernel (non-finite, or sum outside 0.5-1.5)",
            numRejected, filename)
    return result


class FitKernelSkyModelConfig(Config):
    """Configuration for FitKernelSkyModelTask"""
    kernelFiles = DictField(keytype=str, itemtype=str, default={},
                            doc="Per-fiber kernel file for each arm (prototype: to become a calibration)")
    oversample = Field(dtype=float, default=1.25, doc="Spline knots per pixel")
    mask = ListField(dtype=str,
                     default=["NO_DATA", "BAD_FLAT", "BAD_FIBERNORMS", "SUSPECT", "BAD", "SAT", "CR"],
                     doc="Mask planes to exclude from the fit")
    rejIterations = Field(dtype=int, default=2, doc="Rejection iterations")
    rejThreshold = Field(dtype=float, default=4.0, doc="Rejection threshold (sigma)")
    initialRejThreshold = Field(dtype=float, default=30.0,
                                doc="If > 0 (0:  none), a first rejection pass at this threshold (sigma) "
                                    "before the rejIterations passes at rejThreshold, so that a wild "
                                    "unmasked pixel (a slow proton of 1e5 e-) is removed without the good "
                                    "pixels its ringing first model pushes past rejThreshold")
    fiberRejThreshold = Field(dtype=float, default=5.0,
                              doc="Reject sky fibers whose mean residual (chi) in the faint half of their "
                                  "pixels, or whose rms chi, is more than this many robust sigma from the "
                                  "other sky fibers' (light that is not sky-shaped:  objects, bright "
                                  "neighbours);  0:  never")
    minUsedFraction = Field(dtype=float, default=0.9,
                            doc="Report sky fibers keeping fewer than this fraction of their good pixels "
                                "after rejection")
    fitScales = Field(dtype=bool, default=True,
                      doc="Fit each sky fiber's scale (median 1) while building the model, so that the model "
                          "is the typical fiber's sky, robust against fibers with low or high throughput? "
                          "(Every fiber is subtracted with scale 1, i.e. its norm.)")
    kernelStep = DictField(keytype=str, itemtype=float, default={},
                           doc="Spacing of the kernels' taps in wavelength (nm) for each arm; absent or 0: "
                               "pixels")
    knotPhase = Field(dtype=float, default=0.0, doc="Phase of the knot grid, in units of the knot spacing")
    componentFiles = DictField(keytype=str, itemtype=str, default={},
                               doc="Fine-structure components for each arm (npz:  fine knots FULLKNOTS and, "
                                   "per spectrograph, smN_U, components x coefficients on them):  the model "
                                   "is a spline at oversample knots per pixel plus numComponents components, "
                                   "each with its own amplitude;  absent:  none")
    numComponents = Field(dtype=int, default=-1, doc="Number of componentFiles components used;  -1:  all")
    lineShapeFiles = DictField(keytype=str, itemtype=str, default={},
                               doc="Static line shapes for each arm (npz:  fine knots FULLKNOTS, and per "
                                   "spectrograph the shapes' coefficients on them):  the model is a spline "
                                   "at oversample knots per pixel plus one fixed shape per bright line, each "
                                   "with its own amplitude;  absent:  none")
    knotFiles = DictField(keytype=str, itemtype=str, default={},
                          doc="Text file of the spline's interior knots (nm) for each arm, replacing the "
                              "uniform grid (oversample, knotPhase);  absent or empty:  the uniform grid")
    doVariance = Field(dtype=bool, default=True,
                       doc="Calculate the model's variance (the band of the coefficients' covariance)?")
    minSkyFibers = Field(dtype=int, default=1, doc="Minimum number of usable sky fibers")
    commonBackgroundOrder = Field(dtype=int, default=-1,
                                  doc="Order of a Legendre polynomial in t = (wavelength - 800 nm)/170 nm "
                                      "for an additive background common to the fibers in counts (so b/norm "
                                      "in each fiber's normalised data), fitted with the model:  light that "
                                      "every fiber's extraction carries whatever its throughput; -1: none")
    backgroundOrder = Field(dtype=int, default=-1,
                            doc="Order of a polynomial in wavelength fitted to each sky fiber as an additive "
                                "background while building the model (light the scattered-light model "
                                "leaves), so that it doesn't pull the model; -1: none")
    snModel = Field(dtype=float, default=5.0,
                    doc="Signal-to-noise of the model defining the pixels for the kernels' wavelength "
                        "coordinate")
    doLineThroughput = Field(dtype=bool, default=True,
                             doc="Apply each fiber's line throughput relative to its continuum, if the "
                                 "kernel file has it (lineThroughputFactor):  in the fit and in the model")


class FitKernelSkyModelTask(Task):
    """Fit a sky model with each fiber's line-profile kernel

    For one arm of one spectrograph, a single spline in wavelength ``m`` (knots
    ``oversample`` per pixel, no blocks along the slit) is fit to the sky
    fibers so that each sky fiber's data match its kernel applied to the model
    along its own pixels, ``d_f = s_f K_f (x) m``. The kernel takes the
    spectrograph's standard line profile to the fiber's (constant plus a term
    linear in wavelength, half-width ``H`` pixels); fibers without a kernel get
    a delta function. Every fiber's sky is then ``K_f (x) m`` on its own pixels,
    before any resampling.

    The rejection (``rejThreshold``, ``rejIterations``, ``mask``) differs from
    fitSkyModel's defaults.
    """
    ConfigClass = FitKernelSkyModelConfig
    _DefaultName = "fitKernelSky"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._kernels = {}

    def getKernels(self, arm: str) -> Dict[int, np.ndarray]:
        """Each fiber's kernel for an arm (cached)"""
        if arm not in self._kernels:
            filename = self.config.kernelFiles.get(arm)
            if filename:
                self._kernels[arm] = readFiberKernels(filename)
                self.log.info("Read %d fiber kernels for arm %s from %s",
                              len(self._kernels[arm]), arm, filename)
            else:
                self._kernels[arm] = {}
                self.log.warning("No kernel file for arm %s: fitting without kernels", arm)
        return self._kernels[arm]

    def run(self, spectra: PfsFiberArraySet, pfsConfig: PfsConfig, skyFiberId: np.ndarray,
            kernels: Optional[Dict[int, np.ndarray]] = None, kernelStep: Optional[float] = None) -> Struct:
        """Fit the sky model to the sky fibers, and realise it for every fiber

        Parameters
        ----------
        spectra : `PfsFiberArraySet`
            Spectra of one arm of one spectrograph (not modified).
        pfsConfig : `PfsConfig`
            Top-end configuration.
        skyFiberId : `numpy.ndarray` of `int`
            Fibers to fit.
        kernels : `dict` [`int`: `numpy.ndarray`], optional
            Each fiber's kernel; by default from ``kernelFiles`` for the arm.
        kernelStep : `float`, optional
            Spacing of the kernels' taps in wavelength (nm; 0: pixels); by
            default from ``kernelStep`` for the arm.

        Returns
        -------
        sky1d : `KernelOversampledSpline`
            The sky model, with each fiber's kernel:  evaluated on a fiber's
            pixel grid it gives ``K_f (x) m``, in units of ``flux/norm``.
        model : `numpy.ndarray` of `float`, shape ``(numFibers, numPixels)``
            Each fiber's sky, ``sky1d`` evaluated on its pixels; NaN where
            ``sky1d`` is masked (the kernel reaches beyond the array or the
            model's wavelength range).
        scales : `numpy.ndarray` of `float`, shape ``(numFibers,)``
            Sky fibers' scales (1 unless ``fitScales``; NaN for other fibers).
        """
        if kernels is None:
            kernels = self.getKernels(spectra.identity.arm)
        if kernelStep is None:
            kernelStep = self.config.kernelStep.get(spectra.identity.arm, 0.0)
        numFibers, numPixels = spectra.flux.shape
        with np.errstate(invalid="ignore", divide="ignore"):
            data = spectra.flux/spectra.norm
            variance = spectra.variance/spectra.norm**2
        bad = ((spectra.mask & spectra.flags.get(*self.config.mask)) != 0) | ~np.isfinite(data)
        bad |= ~np.isfinite(variance) | (variance <= 0) | ~np.isfinite(spectra.wavelength)
        with np.errstate(invalid="ignore"):
            # weights, not each pixel's
            columnVariance = np.nanmedian(np.where(bad, np.nan, variance), axis=0)
        weight = np.where(bad | ~(columnVariance > 0), 0.0, 1/np.where(columnVariance > 0, columnVariance, 1))
        isSky = np.isin(spectra.fiberId, skyFiberId) & ((weight > 0).sum(axis=1) > 100)
        if isSky.sum() < max(1, self.config.minSkyFibers):
            raise RuntimeError(f"Only {isSky.sum()} usable sky fibers")

        wavelength = spectra.wavelength
        good = weight > 0
        wlMin = np.min([np.min(wavelength[ii][good[ii]]) for ii in np.where(isSky)[0]])
        wlMax = np.max([np.max(wavelength[ii][good[ii]]) for ii in np.where(isSky)[0]])
        dispersion = np.nanmedian(np.diff(np.nanmedian(wavelength[isSky], axis=0)))
        # Knots on a grid fixed in wavelength (not starting at wlMin), so that they don't move with the data's
        # range
        spacing = np.round(dispersion/self.config.oversample, 5)  # the same for any subset of the fibers
        start = (np.floor(wlMin/spacing - self.config.knotPhase) + self.config.knotPhase)*spacing
        inner = np.arange(start, wlMax + 2*spacing, spacing)
        knotFile = self.config.knotFiles.get(spectra.identity.arm, "")
        shapeFile = self.config.lineShapeFiles.get(spectra.identity.arm, "")
        shapes = np.load(shapeFile) if shapeFile else None
        compFile = self.config.componentFiles.get(spectra.identity.arm, "")
        if compFile:
            if shapes is not None:
                raise RuntimeError("Both lineShapeFiles and componentFiles")
            shapes = np.load(compFile)
        if shapes is not None:
            knotFile = None
        # non-uniform knots, fixed in wavelength;  one beyond each end of the data
        if knotFile or shapes is not None:
            allKnots = np.sort(np.loadtxt(knotFile, ndmin=1)) if knotFile else shapes["fullKnots"]
            lo = max(np.searchsorted(allKnots, wlMin, side="right") - 1, 0)
            hi = min(np.searchsorted(allKnots, wlMax, side="left") + 1, len(allKnots))
            inner = allKnots[lo:hi]
            if inner[0] > wlMin or inner[-1] < wlMax:
                raise RuntimeError(f"Knots in {knotFile} ({allKnots[0]}..{allKnots[-1]}) don't cover "
                                   f"the data ({wlMin}..{wlMax})")
        knots = np.concatenate(([inner[0]]*3, inner, [inner[-1]]*3))
        numCoeffs = len(knots) - 4
        reparam = None  # coeffs = reparam @ theta:  a coarse spline and the static line shapes
        if shapes is not None:
            coarseSpacing = np.round(dispersion/self.config.oversample, 5)
            cInner = np.arange(np.ceil(inner[0]/coarseSpacing)*coarseSpacing, inner[-1], coarseSpacing)
            cInner = cInner[(cInner - inner[0] > 0.5*coarseSpacing)
                            & (inner[-1] - cInner > 0.5*coarseSpacing)]
            cInner = np.concatenate(([inner[0]], cInner, [inner[-1]]))
            coarseKnots = np.concatenate(([cInner[0]]*3, cInner, [cInner[-1]]*3))
            Q = coarseToFine(knots, coarseKnots)
            sm = spectra.identity.spectrograph
            if compFile:                # global components:  dense columns, so the solve is dense too
                U = shapes[f"sm{sm}_U"]
                if self.config.numComponents >= 0:
                    U = U[:self.config.numComponents]
                U = U[:, lo:lo + numCoeffs].astype(float)
                U[:, :3] = 0
                U[:, numCoeffs - 3:] = 0
                reparam = sp.hstack([Q, sp.csr_matrix(U.T)]).tocsr()
                self.log.debug("Components:  %d coarse coefficients, %d components", Q.shape[1], U.shape[0])
        if shapes is not None and not compFile:
            sm = spectra.identity.spectrograph
            lineIdx, coefIdx, vals = (shapes[f"sm{sm}_{nn}"] for nn in ("line", "coef", "val"))
            coefIdx = coefIdx - lo       # the shapes' coefficients are indexed on FULLKNOTS
            inside = (coefIdx >= 3) & (coefIdx < numCoeffs - 3)
            lines = np.unique(lineIdx)
            whole = [ll for ll in lines if np.all(inside[lineIdx == ll])]
            keep = np.isin(lineIdx, whole)
            col = np.searchsorted(whole, lineIdx[keep])
            G = sp.csr_matrix((vals[keep], (coefIdx[keep], col)), shape=(numCoeffs, len(whole)))
            reparam = sp.hstack([Q, G]).tocsc()
            # theta in wavelength order, so that its normal equations are banded
            centre = np.array([np.mean(reparam.indices[reparam.indptr[jj]:reparam.indptr[jj + 1]])
                               if reparam.indptr[jj + 1] > reparam.indptr[jj] else 0
                               for jj in range(reparam.shape[1])])
            reparam = reparam[:, np.argsort(centre, kind="stable")].tocsr()
            self.log.debug("Line shapes:  %d coarse coefficients, %d lines", Q.shape[1], len(whole))
        wlMin, wlMax = inner[0], inner[-1]
        inRange = (wavelength >= wlMin) & (wavelength <= wlMax)

        segments = getattr(kernels, "segments", 0)
        sizes = {kk.shape for kk in kernels.values()}
        if len(sizes) > 1:
            raise RuntimeError(f"Kernels of different shapes: {sizes}")
        kernelShape = sizes.pop() if sizes else (2, 13)
        halfWidth = kernelShape[-1]//2
        delta = np.zeros(kernelShape)
        delta[0 if segmentEdges(segments) is None else slice(None), halfWidth] = 1.0
        fiberKernels = np.array([kernels.get(int(ff), delta) for ff in spectra.fiberId])
        shifts = {jj: sp.eye(numPixels, k=-jj, format="csr") for jj in range(-halfWidth, halfWidth + 1)}
        # Pixels whose kernel stays within the array and the model's range
        # (as KernelOversampledSpline.evaluate)
        covered = minimum_filter1d(inRange.astype(np.uint8), 2*halfWidth + 1, axis=1, mode="constant",
                                   cval=0) > 0
        if kernelStep > 0:
            with np.errstate(invalid="ignore"):
                covered = ((wavelength - halfWidth*kernelStep >= wlMin)
                           & (wavelength + halfWidth*kernelStep <= wlMax))

        def basis(ii):
            return BSpline.design_matrix(np.clip(np.nan_to_num(wavelength[ii], nan=wlMin), wlMin, wlMax),
                                         knots, 3).tocsr()

        def kernelRows(ii, tt):
            """The kernel applied to the spline basis on the fiber's pixels:  on pixels, or on wavelength"""
            if kernelStep <= 0:
                kk = fiberKernels[ii]
                wl = np.nan_to_num(wavelength[ii], nan=wlMin)
                taps = np.array([kernelTap(kk, nn, tt, segments, wl)*np.ones(numPixels)
                                 for nn in range(2*halfWidth + 1)])
                return kernelDesign(bases[ii], taps)
            kk = fiberKernels[ii]
            wl = np.nan_to_num(wavelength[ii], nan=wlMin)
            return sum(sp.diags(kernelTap(kk, nn, tt, segments, wl)) @
                       BSpline.design_matrix(np.clip(wl - jj*kernelStep, wlMin, wlMax), knots, 3).tocsr()
                       for nn, jj in enumerate(range(-halfWidth, halfWidth + 1))).tocsr()

        def kernelMatrix(ii, tt):
            kk = fiberKernels[ii]
            return sum(sp.diags(kernelTap(kk, nn, tt, segments,
                                          np.nan_to_num(wavelength[ii], nan=wlMin))) @ shifts[jj]
                       for nn, jj in enumerate(range(-halfWidth, halfWidth + 1))).tocsr()

        nCommon = self.config.commonBackgroundOrder + 1

        def commonBasis(ii):
            """the common background's basis on fiber ii's pixels, in its normalised units (counts/norm)"""
            tt = np.clip(np.nan_to_num((wavelength[ii] - 800.0)/170.0), -1.5, 1.5)
            PP = np.polynomial.legendre.legvander(tt, nCommon - 1)
            with np.errstate(invalid="ignore", divide="ignore"):
                inv = np.where(np.isfinite(spectra.norm[ii]) & (spectra.norm[ii] > 0),
                               1/spectra.norm[ii], 0.0)
            return PP*inv[:, None]

        def solve(rows, scales, use):
            # The normal equations from all the fibers' rows stacked once (per set of rows):
            # A^T W A and A^T W d
            if getattr(solve, "rows", None) is not rows:
                solve.rows = rows
                solve.index = np.array([ii for ii, KB in rows], dtype=int)
                solve.stacked = sp.vstack([KB for ii, KB in rows], format="csr")
                solve.stackedT = solve.stacked.T.tocsr()
                solve.counts = np.diff(solve.stacked.indptr)
                if nCommon > 0:                  # the common background's basis, stacked the same way
                    solve.commonStacked = np.concatenate([commonBasis(ii) for ii in solve.index])
            idx = solve.index
            ss = np.asarray(scales, dtype=float)[:, None]
            ww = np.where(use[idx], weight[idx], 0.0)
            rowWeight = (ww*ss*ss).ravel()
            weighted = solve.stacked.copy()
            weighted.data *= np.repeat(rowWeight, solve.counts)
            AA = solve.stackedT @ weighted
            dd = np.nan_to_num(data[idx] - background[idx])
            bb = solve.stackedT @ (ww*ss*dd).ravel()
            # (the reparameterised fits, componentFiles and knotFiles, don't fit the common background)
            if reparam is not None and compFile:
                from scipy.linalg import cho_factor, cho_solve
                solve.fineNormal = AA
                At = (reparam.T @ AA @ reparam).toarray()
                At[np.diag_indices_from(At)] += 1e-9*At.diagonal().max()
                solve.factor = cho_factor(At, lower=True)
                return reparam @ cho_solve(solve.factor, reparam.T @ bb)
            if reparam is not None:
                solve.fineNormal = AA
                AA = (reparam.T @ AA @ reparam).tocsr()
                bb = reparam.T @ bb
                AA = AA + 1e-9*AA.diagonal().max()*sp.eye(AA.shape[0])
                solve.normal = AA
                return reparam @ spsolve(AA.tocsc(), bb)
            AA = AA + 1e-9*AA.diagonal().max()*sp.eye(numCoeffs)
            # the last fit's normal matrix:  its inverse is the coefficients' covariance
            solve.normal = AA
            if nCommon <= 0:
                return spsolve(AA.tocsc(), bb)
            # The sky and the common background together:  [[A^T W A, A^T W P], [P^T W A, P^T W P]]
            PP = solve.commonStacked
            PW = PP*ww.ravel()[:, None]
            AB = np.asarray(solve.stackedT @ (PP*(ww*ss).ravel()[:, None]))
            BB = PP.T @ PW
            BB = BB + 1e-12*np.trace(BB)*np.eye(nCommon)
            bc = PW.T @ dd.ravel()
            full = sp.bmat([[AA, sp.csr_matrix(AB)], [sp.csr_matrix(AB.T), sp.csr_matrix(BB)]]).tocsc()
            xx = spsolve(full, np.concatenate([bb, bc]))
            solve.common = xx[numCoeffs:]
            common[idx] = (PP @ solve.common).reshape(len(idx), -1)   # on each fiber, normalised units
            return xx[:numCoeffs]

        skyIndex = np.where(isSky)[0]
        use = good & covered
        background = np.zeros_like(data)            # each sky fiber's additive background (backgroundOrder)
        # the background common to the fibers (commonBackgroundOrder)
        common = np.zeros_like(data)
        solve.common = np.zeros(max(nCommon, 0))
        # A first model without kernels:  it defines each fiber's wavelength coordinate for the kernels'
        # linear term (the flux-weighted mean wavelength of the pixels where the model is significant, as the
        # kernels were measured)
        bases = {ii: basis(ii) for ii in skyIndex}
        rows = list(bases.items())
        coeffs = solve(rows, np.ones(len(rows)), use)
        tMean = np.zeros(numFibers)
        tHalf = np.full(numFibers, np.inf)  # t = 0
        for ii in range(numFibers):
            model0 = bases[ii] @ coeffs if ii in bases else basis(ii) @ coeffs
            with np.errstate(invalid="ignore", divide="ignore"):
                sig = (model0/np.sqrt(columnVariance) > self.config.snModel) & good[ii]
            near = (np.convolve(sig.astype(float), np.ones(17), "same") > 0) & good[ii] & covered[ii]
            if near.sum() < 10:
                continue
            ww = np.where(near, model0, 0.0)
            tMean[ii] = np.sum(ww*wavelength[ii])/np.sum(ww)
            tHalf[ii] = 0.5*(np.max(wavelength[ii][near]) - np.min(wavelength[ii][near]))
        wavelengthCoord = getattr(kernels, "wavelengthCoord", None)
        # the kernels' own fixed coordinate, the same for every fiber
        if wavelengthCoord is not None:
            tMean[:], tHalf[:] = wavelengthCoord
        with np.errstate(invalid="ignore"):
            tCoord = np.nan_to_num((wavelength - tMean[:, None])/tHalf[:, None])
        # The model with each sky fiber's kernel, with rejection
        rows = [(ii, kernelRows(ii, tCoord[ii])) for ii in skyIndex]
        lineThroughput = getattr(kernels, "lineThroughput", {}) if self.config.doLineThroughput else {}
        ltWindow = getattr(kernels, "lineThroughputWindow", 41)
        ltPercentile = getattr(kernels, "lineThroughputPercentile", 20.0)
        if lineThroughput:
            # Each sky fiber's line throughput scales its rows:  the factor (1 + t phi) is set by the model
            # without it (its line fraction phi), from a first fit
            coeffs = solve(rows, np.ones(len(rows)), use)
            scaled = []
            for ii, KB in rows:
                cc = lineThroughput.get(int(spectra.fiberId[ii]))
                if cc is not None:
                    factor = lineThroughputFactor(KB @ coeffs, wavelength[ii], cc, ltWindow, ltPercentile,
                                                  covered[ii])
                    KB = (sp.diags(factor) @ KB).tocsr()
                scaled.append((ii, KB))
            rows = scaled
        scales = np.ones(len(rows))
        fiberOK = np.ones(len(rows), dtype=bool)     # sky fibers still in the fit (see fiberRejThreshold)
        nInitial = 1 if self.config.initialRejThreshold > 0 else 0
        nIterations = self.config.rejIterations + nInitial
        for iteration in range(nIterations + 1):
            threshold = self.config.initialRejThreshold if iteration < nInitial else self.config.rejThreshold
            coeffs = solve(rows, scales, use)
            faintMean = np.full(len(rows), np.nan)  # each fiber's mean chi in the faint half of its pixels
            rmsChi = np.full(len(rows), np.nan)
            for nn, (ii, KB) in enumerate(rows):
                fit = KB @ coeffs
                ww = np.where(use[ii], weight[ii], 0.0)
                if self.config.fitScales:
                    if iteration == 0:
                        # A robust first scale, the median ratio where the model is significant, so that a few
                        # wild unmasked pixels (e.g. 3e5 counts in four pixels of one SKY fiber) can't set
                        # it and the rejection, relative to it, can't then discard the fiber's good pixels;
                        # the scales returned are least-squares ones over the pixels that survive
                        sig = use[ii] & np.isfinite(data[ii]) & (fit*np.sqrt(ww) > self.config.snModel)
                        scales[nn] = (np.median((data[ii] - common[ii])[sig]/fit[sig])
                                      if sig.sum() >= 10 else 1.0)
                    else:
                        den = np.sum(ww*fit*fit)
                        scales[nn] = (np.sum(ww*fit*np.nan_to_num(data[ii] - background[ii] - common[ii]))/den
                                      if den > 0 else 1.0)
                # the additive background:  a polynomial in wavelength
                if self.config.backgroundOrder >= 0:
                    xx = np.linspace(-1, 1, len(fit))
                    AB = np.array([xx**kk for kk in range(self.config.backgroundOrder + 1)]).T
                    rr = np.nan_to_num(data[ii] - scales[nn]*fit)
                    sw = np.sqrt(ww)
                    cc = np.linalg.lstsq(AB*sw[:, None], rr*sw, rcond=None)[0]
                    background[ii] = AB @ cc
                resid = (data[ii] - scales[nn]*fit - background[ii] - common[ii])/np.sqrt(
                    np.where(variance[ii] > 0, variance[ii], np.inf))
                if fiberOK[nn]:
                    inUse = use[ii] & np.isfinite(resid)
                    if inUse.sum() > 100:
                        model_ = scales[nn]*fit
                        faint = inUse & (model_ <= np.median(model_[inUse]))
                        faintMean[nn] = np.mean(resid[faint])
                        rmsChi[nn] = np.sqrt(np.mean(resid[inUse]**2))
                if iteration < nIterations:
                    use[ii] &= ~(np.abs(resid) > threshold)
            if nInitial <= iteration < nIterations and self.config.fiberRejThreshold > 0:
                # Sky fibers carrying light that isn't sky-shaped (an object, a bright neighbour) can't be
                # described by a scaled sky:  reject them as a whole, robustly against the other sky fibers,
                # and fit again
                bad = np.zeros(len(rows), dtype=bool)
                for stat, twoSided in ((faintMean, True), (rmsChi, False)):
                    ok_ = fiberOK & np.isfinite(stat)
                    if ok_.sum() < 10:
                        continue
                    med = np.median(stat[ok_])
                    sig = 1.4826*np.median(np.abs(stat[ok_] - med))
                    if sig > 0:
                        z = (stat - med)/sig
                        bad |= ok_ & ((np.abs(z) if twoSided else z) > self.config.fiberRejThreshold)
                for nn in np.flatnonzero(bad):
                    use[rows[nn][0]] = False
                fiberOK &= ~bad
            if self.config.fitScales:
                scales[~fiberOK] = 1.0               # placeholders:  these fibers no longer enter the fit
                scales /= robustMean(scales[fiberOK])
        if self.config.fitScales:
            # The final scales:  weighted least squares (a mean) over each fiber's surviving pixels,
            # then the model for them (the scales were updated after the last solve)
            for nn, (ii, KB) in enumerate(rows):
                fit = KB @ coeffs
                ww = np.where(use[ii], weight[ii], 0.0)
                den = np.sum(ww*fit*fit)
                scales[nn] = (np.sum(ww*fit*np.nan_to_num(data[ii] - background[ii] - common[ii]))/den
                              if den > 0 else 1.0)
            scales /= robustMean(scales[fiberOK])
            coeffs = solve(rows, scales, use)
            scales[~fiberOK] = np.nan                # rejected fibers have no scale
        # Each sky fiber's fraction of its good pixels that survived the rejection:  a fiber that loses many
        # is not described by a scaled sky (or has bad pixels the masks missed), and is reported
        usedFraction = np.full(numFibers, np.nan)
        for ii in skyIndex:
            nGood = np.sum(good[ii] & covered[ii])
            usedFraction[ii] = np.sum(use[ii])/nGood if nGood > 0 else np.nan
        rejectedFibers = spectra.fiberId[[ii for nn, (ii, KB) in enumerate(rows) if not fiberOK[nn]]]
        if len(rejectedFibers) > 0:
            self.log.info("Rejected %d sky fibers of %s as not sky-like: %s",
                          len(rejectedFibers), spectra.identity, rejectedFibers.tolist())
        lost = skyIndex[(usedFraction[skyIndex] < self.config.minUsedFraction)
                        & ~np.isin(spectra.fiberId[skyIndex], rejectedFibers)]
        if len(lost) > 0:
            self.log.warning("%d sky fibers of %s kept fewer than %.0f%% of their pixels: %s",
                             len(lost), spectra.identity, 100*self.config.minUsedFraction,
                             spectra.fiberId[lost].tolist())
        haveKernel = np.array([int(ff) in kernels for ff in spectra.fiberId], dtype=bool)
        # The coefficients' covariance:  the inverse of the normal equations, whose weights are the inverse of
        # each pixel column's median variance, so it is the model's own noise in the units of data/norm.  Only
        # its band is needed for the model's variance on any fiber
        if self.config.doVariance and reparam is not None and compFile:
            from scipy.linalg import cho_solve
            C = cho_solve(solve.factor, np.eye(reparam.shape[1]))
            RC = np.asarray(reparam @ C)
            coo = solve.fineNormal.tocoo()
            wf = int(np.max(np.abs(coo.row - coo.col)))
            covariance = np.zeros((wf + 1, numCoeffs))
            for dd in range(wf + 1):
                covariance[dd, :numCoeffs - dd] = np.asarray(
                    reparam[:numCoeffs - dd].multiply(RC[dd:]).sum(axis=1)).ravel()
        else:
            covariance = bandedSelectedInverse(solve.normal) if self.config.doVariance else None
        if covariance is not None and reparam is not None and not compFile:
            # the fine coefficients' covariance R C_theta R^T, within the fine normal matrix's band
            wt = covariance.shape[0] - 1
            nt = covariance.shape[1]
            Ct = sp.diags([covariance[dd, :nt - dd] for dd in range(wt + 1)], [-dd for dd in range(wt + 1)],
                          shape=(nt, nt))
            Ct = (Ct + sp.triu(Ct.T, 1)).tocsr()
            Cf = (reparam @ Ct @ reparam.T).tocsr()
            coo = solve.fineNormal.tocoo()
            wf = int(np.max(np.abs(coo.row - coo.col)))
            covariance = np.zeros((wf + 1, numCoeffs))
            for dd in range(wf + 1):
                covariance[dd, :numCoeffs - dd] = Cf.diagonal(-dd)
        ltCoeffs = None
        if lineThroughput:
            degree = max(len(cc) for cc in lineThroughput.values())
            ltCoeffs = np.array([lineThroughput.get(int(ff), np.full(degree, np.nan))
                                 for ff in spectra.fiberId[haveKernel]]).reshape(haveKernel.sum(), degree)
        sky1d = KernelOversampledSpline(knots, coeffs, 3, spectra.fiberId[haveKernel],
                                        fiberKernels[haveKernel], tMean[haveKernel], tHalf[haveKernel], 0.0,
                                        kernelStep, covariance, segments, ltCoeffs, ltWindow, ltPercentile)
        evaluated = sky1d.evaluate(wavelength, spectra.fiberId, np.zeros((numFibers, 2)), withVariance=False)
        model = np.where(evaluated.masks, np.nan, evaluated.values)
        fiberScales = np.full(numFibers, np.nan)
        fiberScales[skyIndex] = scales
        self.log.info("Fit kernel sky model to %d sky fibers (%d with a kernel, %d with a line throughput) "
                      "of %s",
                      len(skyIndex), np.sum([int(ff) in kernels for ff in spectra.fiberId[skyIndex]]),
                      np.sum([int(ff) in lineThroughput for ff in spectra.fiberId[skyIndex]]),
                      spectra.identity)
        # the common background in counts on every fiber (commonBackgroundOrder)
        commonBackground = None
        if nCommon > 0:
            tt = np.clip(np.nan_to_num((wavelength - 800.0)/170.0), -1.5, 1.5)
            commonBackground = np.polynomial.legendre.legval(tt, solve.common)
            self.log.info("Common background (counts) at t = -1, 0, 1:  %s",
                          np.polynomial.legendre.legval([-1, 0, 1], solve.common))
        # each sky fiber's additive background (backgroundOrder), else NaN
        backgrounds = np.full_like(data, np.nan)
        if self.config.backgroundOrder >= 0:
            backgrounds[skyIndex] = background[skyIndex]
        return Struct(sky1d=sky1d, model=model, scales=fiberScales, backgrounds=backgrounds,
                      usedFraction=usedFraction,
                      commonBackground=commonBackground, commonCoeffs=solve.common,
                      rejectedFibers=rejectedFibers, tMean=tMean, tHalf=tHalf)


def coarseToFine(fineKnots, coarseKnots, order=3, samples=6):
    """The matrix Q taking a spline's coefficients on ``coarseKnots`` to the least-squares nearest spline
    on ``fineKnots`` (exact when the coarse knots are among the fine ones);  sparse, shape
    (len(fineKnots) - order - 1, len(coarseKnots) - order - 1)"""
    inner = np.unique(fineKnots)
    xx = np.concatenate([np.linspace(aa, bb, samples, endpoint=False)
                         for aa, bb in zip(inner[:-1], inner[1:])] + [inner[-1:]])
    xx = np.clip(xx, coarseKnots[order], coarseKnots[-order - 1])
    Bf = BSpline.design_matrix(xx, fineKnots, order).tocsc()
    Bc = BSpline.design_matrix(xx, coarseKnots, order).tocsc()
    Q = spsolve((Bf.T @ Bf).tocsc(), (Bf.T @ Bc).tocsc())
    Q = sp.csr_matrix(Q)
    Q.data[np.abs(Q.data) < 1e-8] = 0
    Q.eliminate_zeros()
    return Q


def subtractKernelSky(spectra: PfsFiberArraySet, pfsConfig: PfsConfig,
                      sky1d: KernelOversampledSpline) -> None:
    """Subtract the kernel sky model

    This is `subtractSky1d`, as the downstream tasks apply ``sky1d``.

    Parameters
    ----------
    spectra : `PfsFiberArraySet`
        Spectra from which to subtract the sky. The spectra are modified.
    pfsConfig : `PfsConfig`
        Top-end configuration.
    sky1d : `KernelOversampledSpline`
        The sky model, from `FitKernelSkyModelTask.run`.
    """
    subtractSky1d(spectra, pfsConfig, sky1d)
