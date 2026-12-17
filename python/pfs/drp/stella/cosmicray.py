from __future__ import annotations

import functools
import itertools
import math
import warnings
from collections import defaultdict
from collections.abc import Mapping
from typing import ClassVar, Iterable, List, Type, TYPE_CHECKING

import numpy as np
from scipy import integrate, ndimage, optimize, stats
from lsst.afw.detection import setMaskFromFootprintList
from lsst.afw.image import MaskedImageF
from lsst.ip.isr.isrFunctions import growMasks
from lsst.meas.algorithms import findCosmicRays, FindCosmicRaysConfig, GaussianPsfFactory
from lsst.pex.config import Config, ChoiceField, ConfigField, ConfigurableField, DictField, Field, ListField
from lsst.pex.config import makePropertySet
from lsst.pex.exceptions import LengthError
from lsst.pipe.base import PipelineTask, PipelineTaskConfig, PipelineTaskConnections, Struct
from lsst.pipe.base import QuantumContext
from lsst.pipe.base.connectionTypes import Input as InputConnection
from lsst.pipe.base.connectionTypes import Output as OutputConnection
from lsst.pipe.base.connections import InputQuantizedConnection, OutputQuantizedConnection
from lsst.pipe.base.connections import QuantaAdjuster
from pfs.drp.stella.utils.math import robustRms

from .repair import PfsRepairTask

if TYPE_CHECKING:
    from lsst.daf.butler import Butler, DataCoordinate
    from lsst.afw.image import Exposure, MaskedImage, Mask
    from lsst.afw.detection import Psf

__all__ = (
    "CosmicRayTask",
    "findSlowProtons",
    "gaussianMinimumStatistics",
    "leaveOneOutMedian",
    "minimumTailFactor",
    "nanMedian",
)


@functools.lru_cache
def gaussianMinimumStatistics(variances: tuple[float, ...]) -> tuple[float, float]:
    """Return the mean and variance of the minimum of zero-mean Gaussians

    The minimum of independent samples from N(0, v_j) has the probability
    density ``sum_j φ_j(x) prod_{k != j} (1 - Φ_k(x))``. For two samples, the
    mean is ``-sqrt(v_mean/pi)`` and the variance ``(1 - 1/pi) v_mean``,
    whatever the individual variances (``v_mean`` is their mean).

    Parameters
    ----------
    variances : `tuple` of `float`
        Variance of each sample. Callers should round these, as the results
        are cached.

    Returns
    -------
    mean : `float`
        Expected value of the minimum (negative for more than one sample).
    variance : `float`
        Variance of the minimum.
    """
    if len(variances) < 1 or min(variances) <= 0:
        raise ValueError(f"Variances must be positive: {variances}")
    if len(variances) == 1:
        return 0.0, float(variances[0])
    sigmas = np.sqrt(np.array(variances, dtype=float))

    def pdf(x):
        density = stats.norm.pdf(x, scale=sigmas)
        survival = stats.norm.sf(x, scale=sigmas)
        return sum(density[jj]*np.prod(np.delete(survival, jj)) for jj in range(len(sigmas)))

    limit = 12*sigmas.max()
    mean = integrate.quad(lambda x: x*pdf(x), -limit, limit, points=[0.0], limit=200)[0]
    meanSquare = integrate.quad(lambda x: x**2*pdf(x), -limit, limit, points=[0.0], limit=200)[0]
    return mean, meanSquare - mean**2


@functools.lru_cache
def minimumTailFactor(variance: float, others: tuple[float, ...], nSigma: float = 5.0) -> float:
    """Return the factor by which to scale the noise of a difference from a minimum

    For a Gaussian ``X`` with zero mean and variance ``variance``, and the
    debiased minimum ``M`` of independent zero-mean Gaussians with variances
    ``others`` (see `gaussianMinimumStatistics`), the difference ``X - M``
    has the variance ``variance + Var(M)``, but its upper tail is heavier
    than that of a Gaussian, because the minimum has a heavy lower tail. We
    return the factor by which to multiply the standard deviation so that
    the probability of exceeding ``nSigma`` standard deviations is that of
    a Gaussian.

    Parameters
    ----------
    variance : `float`
        Variance of ``X``.
    others : `tuple` of `float`
        Variances of the Gaussians whose minimum is taken. Callers should
        round these, as the results are cached.
    nSigma : `float`, optional
        Number of standard deviations at which to match the tails.

    Returns
    -------
    factor : `float`
        Factor (at least unity) by which to multiply the standard deviation
        of ``X - M``; unity if ``others`` has fewer than two elements, as the
        difference is then Gaussian.
    """
    if len(others) < 2:
        return 1.0
    mean, varMin = gaussianMinimumStatistics(others)
    sigmas = np.sqrt(np.array(others, dtype=float))
    sigma = np.sqrt(variance + varMin)
    limit = 12*max(sigmas.max(), np.sqrt(variance))

    def pdf(y):
        density = stats.norm.pdf(y, scale=sigmas)
        survival = stats.norm.sf(y, scale=sigmas)
        return sum(density[jj]*np.prod(np.delete(survival, jj)) for jj in range(len(sigmas)))

    def excess(factor):
        """Probability of exceeding nSigma*factor*sigma, relative to the Gaussian probability"""
        threshold = nSigma*factor*sigma
        prob = integrate.quad(
            lambda y: pdf(y)*stats.norm.sf(threshold + y - mean, scale=np.sqrt(variance)),
            -limit,
            limit,
            points=[0.0],
            limit=400,
        )[0]
        return np.log(prob/stats.norm.sf(nSigma))

    if excess(1.0) <= 0:
        return 1.0
    return optimize.brentq(excess, 1.0, 3.0, xtol=1.0e-4)


def nanMedian(values: np.ndarray) -> np.ndarray:
    """Return the median of a stack of images, ignoring NaNs

    This gives the same result as ``np.nanmedian(values, axis=0)``, but more
    than twice as fast for a stack of a few full-detector images: for a short
    axis containing NaNs, numpy's ``nanmedian`` goes through masked arrays.

    We sort the stack along the image axis (which puts NaNs last), and take
    the mean of the ``(m - 1)//2``-th and ``m//2``-th values, where ``m`` is
    the number of usable (not NaN) values at the pixel (the same element if
    ``m`` is odd). A full sort is needed rather than a partition, because
    ``m``, and so the positions of the middle elements, varies from pixel to
    pixel, whereas ``np.partition`` takes the same positions for every pixel;
    with only a handful of images the sort costs little more anyway.

    Parameters
    ----------
    values : `numpy.ndarray`
        Image cube with shape (nImages, ...); NaN values are ignored.

    Returns
    -------
    median : `numpy.ndarray`
        Median of the images, with shape ``values.shape[1:]``; NaN where no
        image has a usable value.
    """
    num = values.shape[0]
    numUsable = (~np.isnan(values)).sum(axis=0)
    ordered = np.sort(values, axis=0)  # NaNs are sorted last
    lower = np.take_along_axis(ordered, np.clip((numUsable - 1)//2, 0, None)[np.newaxis], axis=0)[0]
    upper = np.take_along_axis(ordered, np.clip(numUsable//2, 0, num - 1)[np.newaxis], axis=0)[0]
    median = 0.5*(lower + upper)
    median[numUsable == 0] = np.nan
    return median


def leaveOneOutMedian(values: np.ndarray) -> np.ndarray:
    """Return, for each image of a stack, the median of the *other* images

    This is equivalent to calling ``np.nanmedian(values[others], axis=0)``
    for each image, but much faster: that would take one median per image,
    and numpy's ``nanmedian`` of a short axis containing NaNs goes through
    masked arrays, which is slow.

    Instead we sort the stack once along the image axis, and use each image's
    rank in that order. If an image is the ``r``-th smallest at a pixel,
    then the ``j``-th smallest of the *others* is the ``j``-th smallest of all
    the images if ``j < r``, and the ``(j + 1)``-th otherwise. The median of
    the ``m`` other usable values is the mean of the ``(m - 1)//2``-th and
    ``m//2``-th smallest of them (the same element if ``m`` is odd).

    A full sort is needed rather than a partition: the number of usable (not
    NaN) values varies from pixel to pixel, so the positions of the middle
    elements do too, whereas ``np.partition`` takes the same positions for
    every pixel. With only a handful of images the sort costs little more
    than a partition would.

    Parameters
    ----------
    values : `numpy.ndarray`
        Image cube with shape (nImages, ...); NaN values are ignored.

    Returns
    -------
    median : `numpy.ndarray`
        For each image, the median of the other images, with the same shape
        as ``values``; NaN where no other image has a usable value.
    """
    num = values.shape[0]
    isUsable = ~np.isnan(values)
    numOthers = isUsable.sum(axis=0) - isUsable  # Number of usable values among the others
    order = np.argsort(values, axis=0)  # NaNs are sorted last
    ordered = np.take_along_axis(values, order, axis=0)
    rank = np.empty_like(order)  # rank[i] = position of image i in the sorted order
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(num).reshape((-1,) + (1,)*(values.ndim - 1)),
                                                   order.shape), axis=0)

    def otherValue(index: np.ndarray) -> np.ndarray:
        """Return the index-th smallest value of the others, for each image"""
        index = np.clip(index, 0, None)
        index = np.where(index >= rank, index + 1, index)  # Skip over the image itself
        return np.take_along_axis(ordered, np.clip(index, 0, num - 1), axis=0)

    median = 0.5*(otherValue((numOthers - 1)//2) + otherValue(numOthers//2))
    median[numOthers == 0] = np.nan
    return median


def findSlowProtons(
    image: np.ndarray,
    variance: np.ndarray,
    crMask: np.ndarray,
    coreThreshold: float,
    linkThreshold: float,
    nSigma: float,
    maxLink: int,
    nGrow: int,
    clean: np.ndarray | None = None,
    minContrast: float = 10.0,
    saturated: np.ndarray | None = None,
    saturationLevel: np.ndarray | float | None = None,
) -> np.ndarray:
    """Find the pixels contaminated by slow protons in a difference image

    Slow protons (and other heavily-ionising events) deposit so much charge
    that the bright parts of their tracks are as wide as the PSF, so the
    morphological CR finder misses them; it usually only flags the narrow
    ends of the track. We use those flagged ends to identify the event, and
    link in the rest of it by hysteresis:

    - seeds: pixels brighter than ``coreThreshold`` lying in a connected
      ``nSigma`` region that either contains at least one CR pixel, or (if
      ``clean`` is provided) whose peak exceeds ``minContrast`` times the
      largest absolute value of ``clean`` within two pixels of the region.
      The latter catches events that the CR finder doesn't flag at all
      (very wide events, and events that are saturated and interpolated in
      ISR), while rejecting residuals of bright features in ``clean``.
      Pixels in ``saturated`` are treated as part of a bright core, whatever
      value ISR interpolated into them, but must pass the same tests (for
      which their value is taken to be ``saturationLevel``);
    - link (unbounded) through connected pixels brighter than
      ``linkThreshold``;
    - link (at most ``maxLink`` steps) through pixels above ``nSigma``;
    - grow the pixels not already in ``crMask`` by ``nGrow`` pixels (so
      that the narrow, already-masked, parts of tracks aren't broadened).

    Bounding the final, faint, link stops the mask leaking along imperfectly
    subtracted spectral traces.

    Parameters
    ----------
    image : `numpy.ndarray`
        Difference image (the exposure minus the clean image), in electrons.
    variance : `numpy.ndarray`
        Variance of ``image``.
    crMask : `numpy.ndarray` of `bool`
        Pixels already identified as cosmic rays.
    coreThreshold : `float`
        Minimum value of a pixel in the bright core of an event.
    linkThreshold : `float`
        Minimum value of a bright pixel linked to the core.
    nSigma : `float`
        Significance threshold for the faint wings of an event.
    maxLink : `int`
        Maximum number of steps to link into the faint wings.
    nGrow : `int`
        Number of pixels by which to grow the pixels not in ``crMask``.
    clean : `numpy.ndarray`, optional
        The clean image (scaled to match ``image``) that was subtracted to
        make ``image``. If not provided, seeds must touch a CR.
    minContrast : `float`
        Minimum ratio of the peak of an event not touching a CR to the
        nearby absolute value of ``clean``.
    saturated : `numpy.ndarray` of `bool`, optional
        Pixels saturated in this exposure but not in all of the exposures
        from which ``clean`` was made (e.g., the saturated parts of a CR).
    saturationLevel : `numpy.ndarray` or `float`, optional
        Saturation level (electrons) of each pixel, or of all pixels: the
        smallest value a saturated pixel can have had. Where it is not
        provided or not finite, ``coreThreshold`` is used.

    Returns
    -------
    protons : `numpy.ndarray` of `bool`
        Pixels contaminated by slow protons.
    """
    connectivity = np.ones((3, 3), dtype=bool)
    with np.errstate(invalid="ignore"):
        sigma = np.sqrt(np.where(variance > 0, variance, np.inf))
        significant = ((image > nSigma*sigma) & np.isfinite(image)) | crMask
        bright = (image > linkThreshold) & significant
        core = (image > coreThreshold) & significant
    if saturated is not None:
        significant |= saturated
        bright |= saturated
        core |= saturated

    # Seeds: bright cores that are connected to an identified CR, or that
    # stand out from the clean image
    labels, num = ndimage.label(significant, structure=connectivity)
    isSeed = np.zeros(num + 1, dtype=bool)
    isSeed[np.unique(labels[crMask])] = True
    if clean is not None:
        candidates = np.unique(labels[core])
        candidates = candidates[(candidates > 0) & ~isSeed[candidates]]
        boxes = ndimage.find_objects(labels)
        for ii in candidates:
            yy, xx = boxes[ii - 1]
            box = (slice(max(yy.start - 2, 0), yy.stop + 2), slice(max(xx.start - 2, 0), xx.stop + 2))
            region = labels[box] == ii
            near = ndimage.binary_dilation(region, structure=connectivity, iterations=2)
            peak = np.nanmax(image[box][region])
            isSaturated = region & saturated[box] if saturated is not None else None
            if isSaturated is not None and np.any(isSaturated):
                # A saturated pixel's true value is at least the saturation level, not what ISR interpolated
                level = coreThreshold
                if saturationLevel is not None:
                    values = np.broadcast_to(saturationLevel, image.shape)[box][isSaturated]
                    if np.any(np.isfinite(values)):
                        level = max(level, np.nanmin(values))
                peak = max(peak, level)
            background = np.nanmax(np.abs(clean[box][near]))
            isSeed[ii] = peak > minContrast*background
    isSeed[0] = False
    seeds = core & isSeed[labels]
    if not np.any(seeds):
        return seeds

    # Link through bright pixels
    labels, _ = ndimage.label(bright, structure=connectivity)
    ids = np.unique(labels[seeds])
    protons = np.isin(labels, ids[ids > 0]) | seeds

    # Link into the faint wings, and grow, in a window around each group of
    # pixels found so far rather than over the whole image: there are usually
    # few of them, and full-image dilations would dominate the time. Each
    # step of the link and of the grow moves at most one pixel, so nothing
    # can get further than maxLink + nGrow pixels from the group, and what a
    # pixel reaches doesn't depend on the other groups: doing each window
    # separately and combining the results gives the same answer as doing
    # the whole image at once.
    pad = maxLink + max(nGrow, 0) + 1
    groups, _ = ndimage.label(protons, structure=connectivity)
    result = protons.copy()
    for yy, xx in ndimage.find_objects(groups):
        window = (
            slice(max(yy.start - pad, 0), yy.stop + pad),
            slice(max(xx.start - pad, 0), xx.stop + pad),
        )
        local = protons[window]
        # Bounded link into the faint wings
        for _ in range(maxLink):
            linked = ndimage.binary_dilation(local, structure=connectivity) & significant[window]
            if np.array_equal(linked, local):
                break
            local = linked

        # Grow only the pixels the CR finder missed: growing the whole region would
        # broaden the narrow, already-masked, parts of the tracks
        if nGrow > 0:
            missed = local & ~crMask[window]
            local = local | ndimage.binary_dilation(missed, structure=connectivity, iterations=nGrow)
        result[window] |= local
    return result


class CosmicRayConnections(
    PipelineTaskConnections,
    dimensions=("instrument", "visit", "arm", "spectrograph"),
):
    inputExposures = InputConnection(
        name="postISRCCD",
        doc="Exposure to repair",
        storageClass="Exposure",
        dimensions=("instrument", "visit", "arm", "spectrograph"),
        multiple=True,
    )

    masks = OutputConnection(
        name="crMask",
        doc="Cosmic ray mask",
        storageClass="Mask",
        dimensions=("instrument", "visit", "arm", "spectrograph"),
        multiple=True,
    )
    outputExposures = OutputConnection(
        name="calexp",
        doc="Exposure with cosmic rays masked",
        storageClass="Exposure",
        dimensions=("instrument", "visit", "arm", "spectrograph"),
        multiple=True,
    )

    def __init__(self, *, config=None):
        super().__init__(config=config)
        if not config:
            return
        if not self.config.doWriteExposure:
            self.outputs.remove("outputExposures")

    def groupingAuto(self, instrument: str, visitList: Iterable[int], butler: Butler) -> dict[int, int]:
        """Adjust the quanta using the 'auto' grouping algorithm.

        We group visits by their pfsDesignId and visit0, which are stored in the
        pfsConfig, and by their lamps and observation type, from the visit
        record. Darks taken while a field's pfsConfig is loaded carry its
        design and visit0, but must not share a group with its science
        exposures: a dark is no model of a science image.

        Parameters
        ----------
        instrument : `str`
            Name of the instrument.
        visitList : `iterable` of `int`
            List of visit numbers to group.
        butler : `lsst.daf.butler.Butler`
            Butler to use to retrieve data.

        Returns
        -------
        grouping : `dict` mapping `int` to `int`
            Mapping of visit to group numbers.
        """
        pfsConfigList = {
            visit: butler.get("pfsConfig", instrument=instrument, visit=visit) for visit in visitList
        }
        groupMapping: dict[int, tuple[int, int, str, str]] = {}
        for visit, pfsConfig in pfsConfigList.items():
            record = butler.query_dimension_records("visit", instrument=instrument, visit=visit)[0]
            groupMapping[visit] = (
                pfsConfig.pfsDesignId,
                pfsConfig.visit0,
                record.lamps,
                record.observation_type,
            )
        groups = set(groupMapping.values())
        groupIds = dict(zip(groups, range(len(groups))))
        return {dataId: groupIds[gg] for dataId, gg in groupMapping.items()}

    def groupingSeparate(self, instrument: str, visitList: Iterable[int], butler: Butler) -> dict[int, int]:
        """Adjust the quanta using the separate grouping algorithm.

        Visits are assigned to separate groups.

        Parameters
        ----------
        instrument : `str`
            Name of the instrument.
        visitList : `iterable` of `int`
            List of visit numbers to group.
        butler : `lsst.daf.butler.Butler`
            Butler to use to retrieve data (unused).

        Returns
        -------
        grouping : `dict` mapping `int` to `int`
            Mapping of visit to group numbers.
        """
        return dict(zip(visitList, itertools.count()))

    def groupingAll(self, instrument: str, visitList: Iterable[int], butler: Butler) -> dict[int, int]:
        """Adjust the quanta using the all grouping algorithm.

        All visits are assigned to the same group.

        Parameters
        ----------
        instrument : `str`
            Name of the instrument.
        visitList : `iterable` of `int`
            List of visit numbers to group.
        butler : `lsst.daf.butler.Butler`
            Butler to use to retrieve data (unused).

        Returns
        -------
        grouping : `dict` mapping `int` to `int`
            Mapping of visit to group numbers.
        """
        return {visit: 0 for visit in visitList}

    def groupingManual(self, instrument: str, visitList: Iterable[int], butler: Butler) -> dict[int, int]:
        """Adjust the quanta using the manual grouping algorithm.

        Visits are assigned to groups according to the ``groups`` configuration
        parameter.

        Parameters
        ----------
        instrument : `str`
            Name of the instrument.
        visitList : `iterable` of `int`
            List of visit numbers to group.
        butler : `lsst.daf.butler.Butler`
            Butler to use to retrieve data (unused).

        Returns
        -------
        grouping : `dict` mapping `int` to `int`
            Mapping of visit to group numbers.
        """
        groups = self.config.groups
        return {visit: groups[visit] for visit in visitList}

    def adjust_all_quanta(self, adjuster: QuantaAdjuster) -> None:
        """Customize the set of quanta predicted for this task during quantum
        graph generation.

        Parameters
        ----------
        adjuster : `QuantaAdjuster`
            A helper object that implementations can use to modify the
            under-construction quantum graph.

        Notes
        -----
        This hook is called before `adjustQuantum`, which is where built-in
        checks for `NoWorkFound` cases and missing prerequisites are handled.
        This means that the set of preliminary quanta seen by this method could
        include some that would normally be dropped later.
        """
        dataIdList = list(adjuster.iter_data_ids())
        if len(dataIdList) == 0:
            return

        instrument = set(dataId["instrument"] for dataId in dataIdList)
        if len(instrument) != 1:
            raise RuntimeError("Cannot group data from different instruments")
        instrument = instrument.pop()

        # Get the groups
        menu = dict(
            auto=self.groupingAuto,
            separate=self.groupingSeparate,
            all=self.groupingAll,
            manual=self.groupingManual,
        )
        method = menu[self.config.grouping]
        visitList = set(dataId["visit"] for dataId in dataIdList)
        grouping: Mapping[int, int] = method(instrument, visitList, adjuster.butler)  # visit -> group
        groups: set[int] = set(grouping.values())

        # Sort the dataId list by arm+spectrograph
        camera: dict[(str, int), list[DataCoordinate]] = defaultdict(list)
        for dataId in dataIdList:
            name = (dataId["arm"], dataId["spectrograph"])
            camera[name].append(dataId)

        # Divide each list of dataIds into groups
        for dataIdList in camera.values():
            target: dict[int, list[DataCoordinate]] = {gg: [] for gg in groups}  # group -> list of dataIds
            for dataId in dataIdList:
                visit = dataId["visit"]
                target[grouping[visit]].append(dataId)
            for coordList in target.values():
                if len(coordList) <= 1:
                    continue
                coordList.sort()
                first = coordList[0]
                for other in coordList[1:]:
                    adjuster.add_input(first, "inputExposures", other)
                    if self.config.doWriteExposure:
                        adjuster.move_output(first, "outputExposures", other)
                    adjuster.move_output(first, "masks", other)
                    adjuster.remove_quantum(other)


class CosmicRayConfig(PipelineTaskConfig, pipelineConnections=CosmicRayConnections):
    """Configuration for CosmicRayTask"""
    minVisitsMedian = Field(dtype=int, default=5, doc="Minimum number of visits to use median")
    cleanMask = ListField(
        dtype=str,
        default=["BAD", "SAT", "NO_DATA", "CR"],
        doc=("Mask planes to exclude when constructing the clean image (unless masked in all exposures). "
             "CR is set by ISR for the H4RGs (up-the-ramp CR detection)."),
    )
    modelPsf = GaussianPsfFactory.makeField(doc="Model PSF")
    cosmicray = ConfigField(dtype=FindCosmicRaysConfig, doc="Find cosmic rays")
    grow = Field(dtype=int, default=3, doc="Radius to grow CRs")
    doCosmicRay = Field(dtype=bool, default=True, doc="Remove cosmic rays?")
    doH4MorphologicalCRs = Field(dtype=bool, default=True, doc="""Use morphological CR rejection for H4RGs?
    The up-the-ramp code in ISR tests each pixel on its own, along the ramp, so it cannot use a CR's
    spatial footprint; this pass supplies that.""")
    repair = ConfigurableField(target=PfsRepairTask, doc="Task to repair artifacts; used for single exposure")
    grouping = ChoiceField(
        dtype=str,
        default="auto",
        allowed=dict(
            auto="Select groupings automatically, by pfsConfig, lamps and observation type",
            separate="Visits are in separate groups",
            all="Use all visits in a group",
            manual="Specify the grouping manually",
        ),
        doc="Algorithm to use for grouping visits",
    )
    groups = DictField(
        keytype=int,
        itemtype=int,
        default={},
        doc=(
            "Manual specification of visit groups; only used if grouping=manual. "
            "Keys are the visit numbers, and the values are the group numbers (which may be arbitrary)."
        ),
    )
    doWriteExposure = Field(dtype=bool, default=False, doc="Write CR-masked exposure?")
    scaleFluxMinSnr = Field(dtype=float, default=2.0,
                            doc="Minimum S/N threshold for pixels used to compute per-image flux scales.")
    scaleFluxMinExcessFactor = Field(dtype=float, default=3.0,
                                     doc=("Required excess, over the Gaussian-noise expectation "
                                          "of pixels consistently above `scaleFluxMinSnr` "
                                          "in all images for flux scaling to be trusted."))
    scaleFluxMinNPixels = Field(dtype=int, default=500,
                                doc="Minimum number of pixels passing the S/N cuts")
    outlierNSigma = Field(
        dtype=float,
        default=6.0,
        doc="Threshold (sigma) for the median (over outlierFilterSize x outlierFilterSize pixels) of the "
            "difference between an exposure and the rest of the group, for the pixel to be inconsistent",
    )
    outlierFilterSize = Field(
        dtype=int,
        default=5,
        check=lambda x: x >= 1 and x % 2 == 1,
        doc="Size of the (odd, square) median filter that removes CRs before looking for pixels that are "
            "inconsistent with the rest of the group",
    )
    maxOutlierFraction = Field(
        dtype=float,
        default=0.01,
        doc="Maximum fraction of an exposure's pixels that may be inconsistent with the rest of the group, "
            "before the exposure is treated on its own",
    )
    maxSearchFraction = Field(
        dtype=float,
        default=0.05,
        doc="Maximum fraction of the (unmasked) pixels of an exposure's difference image that may be above "
            "the CR threshold; if there are more, the difference image is wrong and the exposure is treated "
            "on its own. CRs themselves give about 0.4% in a 900 s r-arm exposure, so this allows for "
            "exposures of up to about 10000 s. The search time grows steeply with the fraction: 0.6 s at "
            "0.4%, 11 s at 2%, 60 s at 4.5%, and hours at 30% (a wrongly illuminated exposure)",
    )
    statisticsRowStep = Field(
        dtype=int,
        default=8,
        check=lambda x: x >= 1,
        doc="Use about 1/statisticsRowStep of the rows for the statistics of the group: the noise "
            "normalisation (calculateChiRms) and the search for inconsistent exposures "
            "(findInconsistentExposures; the median filter uses bands of outlierFilterSize rows, but only "
            "their central rows are counted, i.e. 1/(statisticsRowStep*outlierFilterSize) of the rows)",
    )
    doNormalizeChiRms = Field(dtype=bool, default=True,
                              doc=("Normalize chi to have RMS = 1.0 (workaround for imperfect noise model; "
                                   "disable once better characterized)."))
    doSlowProtons = Field(dtype=bool, default=True,
                          doc=("Mask slow protons: very bright, PSF-wide events whose narrow ends are "
                               "identified as CRs? Only applied to CCDs, not H4RGs"))
    slowProtonCoreThreshold = Field(dtype=float, default=20000.0,
                                    doc="Minimum difference-image value (electrons) in a slow proton's core")
    slowProtonLinkThreshold = Field(dtype=float, default=2000.0,
                                    doc="Minimum difference-image value (electrons) to link to a slow proton")
    slowProtonNSigma = Field(dtype=float, default=5.0,
                             doc="Significance threshold for the wings of a slow proton")
    slowProtonMaxLink = Field(dtype=int, default=3,
                              doc="Maximum number of pixels to link into the wings of a slow proton")
    slowProtonGrow = Field(dtype=int, default=1,
                           doc="Number of pixels to grow the parts of slow protons not already masked as CRs")
    slowProtonMinContrast = Field(dtype=float, default=10.0,
                                  doc=("Minimum ratio of the peak of a slow proton not touching a CR to "
                                       "the nearby absolute value of the clean image"))

    def setDefaults(self):
        super().setDefaults()
        self.repair.interp.modelPsf.defaultFwhm = 1.5  # FWHM of the PSF in pixels, for single exposure
        self.modelPsf.defaultFwhm = 4.0  # Not the real PSF FWHM, but this sets the CR finding sensitivity
        # A backstop: a runaway search is stopped (with a fallback to the single-exposure removal) rather
        # than running for hours; about 12% of a 4k x 4k detector, and many times the CR pixels of any
        # real exposure
        self.cosmicray.nCrPixelMax = 2000000


class CosmicRayTask(PipelineTask):
    """Perform cosmic-ray removal

    Exposures are grouped (see ``config.grouping``). For a group of two or more
    exposures, we find CRs in the difference between each flux-scaled
    exposure and a CR-free reference: the median of the exposures if there
    are at least ``config.minVisitsMedian``, otherwise the debiased minimum
    of the other exposures (`calculateReference`). On CCDs, we also mask
    slow protons (`findSlowProtons`). A single exposure is processed with
    the standard single-exposure cosmic-ray removal (``config.repair``), as
    is an exposure that doesn't belong in its group (e.g., a flat taken with
    a different lamp from the others; `findInconsistentExposures`), or
    whose difference image has far too many pixels above threshold.
    """
    ConfigClass: ClassVar[Type[Config]] = CosmicRayConfig
    config: CosmicRayConfig

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.makeSubtask("repair")

    def runQuantum(
            self,
            butler: QuantumContext,
            inputRefs: InputQuantizedConnection,
            outputRefs: OutputQuantizedConnection
    ) -> None:
        """Entry point for running the task under the Gen3 middleware"""
        exposures = butler.get(inputRefs.inputExposures)
        outputs = self.run(exposures)
        butler.put(outputs.masks, outputRefs.masks)
        if self.config.doWriteExposure:
            butler.put(outputs.exposures, outputRefs.outputExposures)

    def run(self, exposures: List["Exposure"]) -> Struct:
        """Perform cosmic-ray removal

        Parameters
        ----------
        exposures : `list` of `lsst.afw.image.Exposure`
            Exposures to repair.

        Returns
        -------
        result : `lsst.pipe.base.Struct`
            Results of cosmic-ray removal:

            ``exposures``
                The input exposures, with their ``CR`` planes set (`list` of
                `lsst.afw.image.Exposure`).
            ``masks``
                The masks of the exposures (`list` of `lsst.afw.image.Mask`).
            ``scales``
                Flux scale of each exposure relative to the clean image; NaN
                for the exposures whose CRs weren't found by comparison with
                the others (a single exposure, an exposure inconsistent with
                the group, or one whose search failed), and for all of them if
                no CR removal was done (`numpy.ndarray` of `float`).
            ``image``
                The clean image the exposures were compared with, or `None`
                if none were (`lsst.afw.image.ImageF`).
        """
        result = Struct(
            exposures=exposures,
            masks=[exp.mask for exp in exposures],
            scales=np.full(len(exposures), np.nan),
            image=None,
        )
        if len(exposures) == 0:
            return result
        if not self.config.doCosmicRay:
            return result
        if exposures[0].getDetector().getName().startswith("n") and not self.config.doH4MorphologicalCRs:
            self.log.info("Morphological CR rejection is disabled for H4RGs")
            return result

        # CRs identified by ISR (on the H4RGs) are cleared by the CR search, so we restore them at the end
        crBit = exposures[0].mask.getPlaneBitMask("CR")
        isrCrs = [(exp.mask.array & crBit) != 0 for exp in exposures]

        if len(exposures) == 1:
            # Single exposure cosmic-ray removal: use the repair task
            self.log.warning("No subtraction possible with single exposure; using sub-optimal CR removal")
            inconsistent = np.ones(1, dtype=bool)
            kept = []
        else:
            # Multiple exposure cosmic-ray removal
            clean = self.calculateCleanImage([exposure.getMaskedImage() for exposure in exposures])
            inconsistent = self.findInconsistentExposures(clean)  # Leaves either none or at least two
            kept = [exp for exp, bad in zip(exposures, inconsistent) if not bad]
        if len(exposures) > 1 and np.any(inconsistent):
            visits = [self.getVisit(exp) for exp in exposures]
            self.log.warning(
                "Exposures %s are inconsistent with the rest of the group (%s); "
                "using sub-optimal single-exposure CR removal for them",
                [vv for vv, bad in zip(visits, inconsistent) if bad],
                [vv for vv, bad in zip(visits, inconsistent) if not bad],
            )
            if kept:
                clean = self.calculateCleanImage([exposure.getMaskedImage() for exposure in kept])
        for exp, bad in zip(exposures, inconsistent):
            if bad:
                self.runSingle(exp)
        if kept:
            searched = self.findCosmicRaysInGroup(kept, clean)
            result.image = clean.image
            result.scales[~inconsistent] = np.where(searched, clean.scales, np.nan)

        # Restore the CRs found by ISR in all the exposures, including those treated on their own (the
        # single-exposure search also clears the CR plane). This is done after finding the overlaps, as
        # ISR finds CRs in each exposure separately.
        for exp, isrCr in zip(exposures, isrCrs):
            exp.mask.array[isrCr] |= crBit

        return result

    def findCosmicRaysInGroup(self, exposures: List["Exposure"], clean: Struct) -> np.ndarray:
        """Find CRs in each of a group of exposures by comparing with the others

        Parameters
        ----------
        exposures : `list` of `lsst.afw.image.Exposure`
            Exposures to search; at least two. Their ``CR`` planes are set.
        clean : `lsst.pipe.base.Struct`
            Result of `calculateCleanImage` for these exposures.

        Returns
        -------
        searched : `numpy.ndarray` of `bool`
            Were the CRs of each exposure found by comparison with the
            others? If not (see `findCosmicRays`), the single-exposure CR
            removal was used.
        """
        psf = self.config.modelPsf.apply()
        # default rms to 1.0 if doNormalizeChiRms is disabled.
        rms = self.calculateChiRms(exposures, clean) if self.config.doNormalizeChiRms else 1.0
        isCcd = not exposures[0].getDetector().getName().startswith("n")
        doSlowProtons = self.config.doSlowProtons and isCcd
        satBit = exposures[0].mask.getPlaneBitMask("SAT")
        saturatedAll = np.logical_and.reduce([(exp.mask.array & satBit) != 0 for exp in exposures])
        saturationLevel = self.getSaturationLevel(exposures[0]) if doSlowProtons else None
        searched = []
        for ii, (exp, scale) in enumerate(zip(exposures, clean.scales)):
            reference = self.calculateReference(clean, ii)
            ok = self.findCosmicRays(
                exp.getMaskedImage(),
                psf,
                reference.image,
                scale,
                rms,
                doSlowProtons,
                saturatedAll,
                saturationLevel,
                reference.covariance,
                reference.tailFactor,
                reference.clip,
            )
            if not ok:
                self.log.warning(
                    "Using sub-optimal single-exposure CR removal for exposure %s", self.getVisit(exp)
                )
                self.runSingle(exp)
            searched.append(ok)
        if sum(searched) >= 2:
            self.findOverlaps([exp.mask for exp, ok in zip(exposures, searched) if ok])
        return np.array(searched, dtype=bool)

    @staticmethod
    def getVisit(exposure: "Exposure") -> int | None:
        """Return the visit of an exposure, for log messages"""
        info = exposure.getInfo()
        return info.getVisitInfo().getId() if info.hasVisitInfo() else None

    def findInconsistentExposures(self, clean: Struct) -> np.ndarray:
        """Find exposures that don't belong in the group

        CRs are found by comparing each exposure with the others, after
        scaling, so that only works if the exposures differ only by a scale
        factor (apart from noise and CRs). An exposure that doesn't (e.g., a
        flat taken with a different lamp, which illuminates the detector
        differently) would have much of its
        pixels flagged as CRs, and spoils the references for the others. The
        flux scale itself is no test: exposures whose exposure times differ by
        large factors are fine, whereas an exposure with the wrong
        illumination can have the right overall level.

        We compare each exposure with the median of the others, and count
        the pixels where the difference is more than ``config.outlierNSigma``
        (either way), after median filtering to remove the CRs (see
        `calculateOutlierFractions`). If the worst exposure has more than a
        fraction ``config.maxOutlierFraction`` of its pixels inconsistent, it
        is rejected, and we repeat with the rest. With only two exposures
        left, we can't tell which is at fault, so both are rejected.

        Parameters
        ----------
        clean : `lsst.pipe.base.Struct`
            Result of `calculateCleanImage`.

        Returns
        -------
        inconsistent : `numpy.ndarray` of `bool`
            Is each exposure inconsistent with the rest of the group?
        """
        num = len(clean.scales)
        inconsistent = np.zeros(num, dtype=bool)
        while (~inconsistent).sum() >= 2:
            candidates = np.flatnonzero(~inconsistent)
            fractions = self.calculateOutlierFractions(clean, candidates)
            worst = np.argmax(fractions)
            if not fractions[worst] > self.config.maxOutlierFraction:
                break
            self.log.info("Fractions of pixels inconsistent with the rest of the group: %s",
                          dict(zip(candidates.tolist(), np.round(fractions, 4).tolist())))
            if len(candidates) == 2:
                inconsistent[candidates] = True
                break
            inconsistent[candidates[worst]] = True
        return inconsistent

    def calculateOutlierFractions(self, clean: Struct, candidates: np.ndarray) -> np.ndarray:
        """Calculate the fraction of each exposure's pixels that are inconsistent with the others

        Each exposure is compared with the median of the other ``candidates``
        (`leaveOneOutMedian`, which sorts the stack once for all the
        exposures), whose variance is that of `calculateCleanImageVariance`
        for the others.

        CRs must not count: they cover about 0.4% of the pixels of a 900 s
        r-arm exposure, and appear both in the exposure (as positive
        differences) and, for small groups, in the others (as negative
        differences), so the fraction of pixels that differ would grow with
        the exposure time. We therefore take the median of the differences
        (in units of sigma) over ``config.outlierFilterSize`` square boxes
        before applying the threshold: CR tracks are only a pixel or two
        wide, so they don't change the median, whereas an exposure that is
        illuminated differently differs over extended regions. Masked pixels
        count as consistent in the median, and pixels masked in all the
        exposures (which aren't excluded from ``clean.stack``, so saturated
        pixels differ by the ratio of the scales) are ignored.

        To save time, we use bands of ``config.outlierFilterSize`` rows,
        spaced so as to use about one row in ``config.statisticsRowStep``,
        and count only the central row of each band, for which the median
        filter is complete: we only need to tell a fraction of about 1% from
        nearly zero.

        Parameters
        ----------
        clean : `lsst.pipe.base.Struct`
            Result of `calculateCleanImage`.
        candidates : `numpy.ndarray` of `int`
            Indices of the exposures in the group.

        Returns
        -------
        fractions : `numpy.ndarray` of `float`
            For each of the ``candidates``, the fraction of its usable pixels
            where the median filtered difference from the median of the others
            is more than ``config.outlierNSigma``.
        """
        size = self.config.outlierFilterSize
        half = size//2
        _, numRows, numCols = clean.stack.shape
        if numRows < size or numCols < size:
            return np.zeros(len(candidates))
        starts = np.arange(0, numRows - size + 1, size*self.config.statisticsRowStep)
        rows = (starts[:, np.newaxis] + np.arange(size)).flatten()  # The rows of the bands
        stack = clean.stack[:, rows][candidates]  # Select the rows first, so that only these rows are copied
        varStack = clean.varStack[:, rows][candidates]
        isUsable = np.isfinite(stack) & np.isfinite(varStack) & (varStack > 0)
        isUsable &= ~clean.maskedAll[rows]
        stack = np.where(isUsable, stack, np.nan)
        median = leaveOneOutMedian(stack)
        # Variance of the median of the others, as in calculateCleanImageVariance: pi/2 times the variance
        # of their inverse-variance weighted mean. The sum of the others' inverse variances is the sum over
        # all the exposures less the exposure's own.
        with np.errstate(divide="ignore", invalid="ignore"):
            invVar = np.where(isUsable, 1.0/varStack, 0.0)
            othersInvVar = invVar.sum(axis=0) - invVar
            variance = (np.pi/2)/othersInvVar
            chi = (stack - median)/np.sqrt(varStack + variance)
        good = np.isfinite(chi)
        chi = np.where(good, chi, 0.0).reshape(len(candidates), len(starts), size, numCols)
        good = good.reshape(chi.shape)[:, :, half, half:numCols - half]  # Centres of the median filter
        numGood = good.sum(axis=(1, 2))

        # The median of the size*size values in a box is above the threshold if and only if more than half
        # of them are, and similarly below -threshold, so instead of median filtering we count the values
        # beyond the threshold in each box, which is much faster: sum over the rows of the band, and then
        # take running sums along the rows.
        def countInBoxes(beyond: np.ndarray) -> np.ndarray:
            """Number of pixels beyond the threshold in the boxes centred on the central rows"""
            cumulative = np.cumsum(beyond.sum(axis=2, dtype=np.int32), axis=2)
            cumulative = np.concatenate([np.zeros_like(cumulative[..., :1]), cumulative], axis=2)
            return cumulative[..., size:] - cumulative[..., :-size]

        threshold = self.config.outlierNSigma
        majority = size*size//2 + 1
        isOutlier = (countInBoxes(chi > threshold) >= majority) | (countInBoxes(chi < -threshold) >= majority)
        numOutliers = (good & isOutlier).sum(axis=(1, 2))
        return np.where(numGood > 0, numOutliers/np.maximum(numGood, 1), 0.0)

    def runSingle(self, exposure: "Exposure") -> "Exposure":
        """Perform cosmic-ray removal on a single exposure

        This is also the fallback for exposures that don't belong in their
        group, which may be pathological; if the CR finder finds too many CR
        pixels (``config.repair.cosmicray.nCrPixelMax``), we give up on the
        exposure (leaving its ``CR`` plane clear) rather than fail the group.
        """
        modelPsfConfig = self.config.repair.interp.modelPsf
        psf = modelPsfConfig.apply()
        exposure.setPsf(psf)
        try:
            self.repair.run(exposure)
        except LengthError as exc:
            self.log.warning(
                "Single-exposure CR search of exposure %s failed: %s", self.getVisit(exposure), exc
            )
            exposure.mask &= ~exposure.mask.getPlaneBitMask("CR")
        return exposure

    def computeFluxScale(self, stack, snrStack, minSnr, minExcessFactor, minNPixels):
        """Compute per-image multiplicative flux scales from a stack.

        Pixels used to determine the scaling are selected using a per-pixel
        S/N map. For each pixel, we require that it is above `minSnr` in
        all images, which rejects pixels contaminated in only one image
        (e.g. cosmic rays).

        The fraction of such high-S/N pixels is compared to the fraction
        expected from a standard normal distribution in S/N units (using
        `minSnr` and the number of images). This uses a Gaussian tail as
        an approximate noise model for S/N.
        If the observed fraction does not exceed this
        expectation by at least `minExcessFactor`, or if the absolute
        number of selected pixels is less than `minNPixels`, the scaling
        is considered unreliable and a RuntimeError is raised.

        Parameters
        ----------
        stack : `numpy.ndarray`
            Image cube with shape (nImages, ny, nx) containing the input
            images; masked pixels are NaN.
        snrStack : `numpy.ndarray`
            Image cube with shape (nImages, ny, nx) containing the per-image
            S/N maps (image / sqrt(variance)); NaN where ``stack`` is, or
            where the variance isn't usable.
        minSnr : `float`
            Minimum S/N threshold in a single image. A pixel must exceed
            this threshold in all images to be used for flux scaling.
        minExcessFactor : `float`
            Factor by which the observed fraction of consistently
            high-S/N pixels must exceed the expectation from pure
            Gaussian noise for flux scaling to be considered reliable.
        minNPixels : `int`
            Minimum number of pixels passing the S/N consistency cuts
            required to compute the flux scales.

        Returns
        -------
        fluxes : `numpy.ndarray`
            Array of length nImages containing the multiplicative flux
            scales, normalised so that their mean is 1.

        Raises
        ------
        RuntimeError
            Raised if the number of selected pixels is too small or if
            their fraction is not significantly above the Gaussian-noise
            expectation.
        """

        def gaussianTailProb(minSnr: float, nImages: int = 1) -> float:
            """One-sided tail probability that a pixel exceeds minSnr in all images.

            Assumes each image has independent standard normal noise Z ~ N(0, 1).
            For one image this returns P(Z > minSnr); for multiple images it
            returns P(Z_1 > minSnr, ..., Z_n > minSnr) = P(Z > minSnr)**nImages.
            """
            pSingle = 0.5 * math.erfc(minSnr / math.sqrt(2.0))
            return pSingle ** nImages

        num, nRows, nCols = stack.shape
        # Build a reference image; the median of ratios is used for the scale.
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # All-NaN pixels
            refImage = np.nanmean(stack, axis=0)
        # Computing a mask where pixels are consistently above minSNR (NaN, i.e. masked, never is).
        with np.errstate(invalid="ignore"):
            maskSNR = np.isfinite(refImage) & np.all(snrStack > minSnr, axis=0)
        # Calculating absolute number and fraction to be compared with a gaussian distribution.
        nPixels = maskSNR.sum()
        fracPixels = nPixels / (nRows * nCols)

        if fracPixels < minExcessFactor * gaussianTailProb(minSnr, num) or nPixels < minNPixels:
            raise RuntimeError("No valid high-flux pixels found to compute flux scales")

        fluxes = np.empty(num, dtype=float)
        for ii in range(num):
            ratios = stack[ii][maskSNR] / refImage[maskSNR]
            fluxes[ii] = np.nanmedian(ratios)

        fluxes /= np.nanmean(fluxes)

        return fluxes

    def calculateCleanImage(self, images: List["MaskedImage"]) -> Struct:
        """Calculate a cleaned image from a list of images

        Parameters
        ----------
        images : `list` of `lsst.afw.image.MaskedImage`
            List of images to clean.

        Returns
        -------
        image : `lsst.afw.image.MaskedImageF`
            Cleaned image: the median of the flux-scaled images if there are
            at least ``config.minVisitsMedian`` of them, otherwise their
            debiased minimum (`calculateDebiasedMinimum`).
        scales : `numpy.ndarray`
            Scaling factor to multiply the cleaned image by to match the
            input image.
        useMedian : `bool`
            Is the clean image the median?
        stack, varStack : `numpy.ndarray`
            Flux-scaled image and variance cubes, with shape (nImages, nRows,
            nCols); masked pixels (``config.cleanMask``) are NaN, unless they
            are masked in all the images.
        maskedAll : `numpy.ndarray` of `bool`
            Pixels masked (``config.cleanMask``) in all the images.
        typical : `numpy.ndarray`
            Median of the flux-scaled variance of each image.
        """
        num = len(images)
        dims = images[0].getDimensions()
        for image in images:
            if image.getDimensions() != dims:
                raise ValueError("Images must have the same dimensions")

        stack = np.empty((num, dims.getY(), dims.getX()), dtype=np.float32)
        varStack = np.empty((num, dims.getY(), dims.getX()), dtype=np.float32)
        maskStack = np.empty((num, dims.getY(), dims.getX()), dtype=bool)

        for ii, image in enumerate(images):
            stack[ii] = image.image.array.copy()
            varStack[ii] = image.variance.array.copy()
            maskStack[ii] = image.mask.array != 0

        # The flux scales use unmasked pixels with a usable variance. Masked pixels are marked with NaN rather
        # than by using numpy masked arrays, which are much slower.
        isUsable = ~maskStack & np.isfinite(varStack) & (varStack > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            snrStack = np.where(isUsable, stack/np.sqrt(varStack), np.nan)

        try:
            fluxes = self.computeFluxScale(
                np.where(maskStack, np.nan, stack),
                snrStack,
                self.config.scaleFluxMinSnr,
                self.config.scaleFluxMinExcessFactor,
                self.config.scaleFluxMinNPixels
            )
        except RuntimeError:
            self.log.warning("Could not calculate per-image scaling falling back to unity...")
            fluxes = np.ones(num)

        # Apply the scales to put all images on a common flux scale
        stack /= fluxes[:, None, None]
        varStack /= fluxes[:, None, None] ** 2

        # Exclude masked pixels, unless they are masked in all images
        cleanMask = images[0].mask.getPlaneBitMask(self.config.cleanMask)
        excluded = np.array([(image.mask.array & cleanMask) != 0 for image in images])
        maskedAll = np.all(excluded, axis=0)
        excluded[:, maskedAll] = False
        stack[excluded] = np.nan
        varStack[excluded] = np.nan

        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # All-NaN images
            typical = np.array([np.nanmedian(var) for var in varStack])

        useMedian = num >= self.config.minVisitsMedian
        clean = MaskedImageF(dims)
        if useMedian:
            clean.image.array[:] = nanMedian(stack)
            clean.variance.array[:] = self.calculateCleanImageVariance(stack, varStack)
        else:
            clean.image.array[:], clean.variance.array[:], _ = self.calculateDebiasedMinimum(
                stack, varStack, typical
            )
        clean.mask.array[:] = 0
        clean.mask.array[~np.isfinite(clean.image.array)] = images[0].mask.getPlaneBitMask("BAD")

        return Struct(
            image=clean,
            scales=fluxes,
            useMedian=useMedian,
            stack=stack,
            varStack=varStack,
            maskedAll=maskedAll,
            typical=typical,
        )

    def calculateDebiasedMinimum(
        self,
        stack: np.ndarray,
        varStack: np.ndarray,
        typical: np.ndarray | None = None,
        target: Struct | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Calculate the minimum of the images, corrected for its bias

        The minimum of the images excludes CRs (which only ever add flux),
        but is biased low by the noise. Assuming Gaussian noise, we add the
        expected offset of the minimum (`gaussianMinimumStatistics`), and set
        the variance to that of the minimum. Both are calculated for the
        relative variances ``typical`` of the images that are used at each
        pixel, scaled by the mean variance of those images at that pixel.
        That is exact for one or two images.

        Parameters
        ----------
        stack : `numpy.ndarray`
            Rescaled image cube with shape (nImages, nRows, nCols); NaN
            values are ignored.
        varStack : `numpy.ndarray`
            Rescaled variance cube with shape (nImages, nRows, nCols).
        typical : `numpy.ndarray`, optional
            Typical variance of each image; if not provided, the images are
            assumed to have the same variance.
        target : `lsst.pipe.base.Struct`, optional
            If provided, the minimum is to be subtracted from another image
            whose typical variance is ``typical`` (`float`), and we calculate
            the factor by which to multiply the standard deviation of the
            difference so that its upper tail matches a Gaussian (see
            `minimumTailFactor`).

        Returns
        -------
        minimum : `numpy.ndarray`
            Debiased minimum of the images. Where no image has a usable
            variance, this is the plain minimum.
        variance : `numpy.ndarray`
            Variance of the debiased minimum (NaN where no image has a
            usable variance).
        tailFactor : `numpy.ndarray`
            Factor by which to multiply the standard deviation of the
            difference from ``target``; unity if ``target`` is not provided.
        """
        num = stack.shape[0]
        if typical is None:
            typical = np.ones(num)
        isGood = np.isfinite(stack) & np.isfinite(varStack) & (varStack > 0)
        numGood = isGood.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # All-NaN slices
            meanVariance = np.where(isGood, varStack, 0.0).sum(axis=0)/numGood
            minimum = np.nanmin(np.where(isGood, stack, np.nan), axis=0)
            noneGood = numGood == 0
            minimum[noneGood] = np.nanmin(stack[:, noneGood], axis=0)
        variance = np.full(minimum.shape, np.nan, dtype=float)

        # The statistics depend on which images are used: identify them by a bit pattern
        pattern = np.zeros(minimum.shape, dtype=np.int64)
        for ii in range(num):
            pattern[isGood[ii]] |= 1 << ii
        tailFactor = np.ones(minimum.shape, dtype=float)
        patterns = np.unique(pattern) if num > 16 else np.flatnonzero(np.bincount(pattern.ravel()))
        for pp in patterns:
            if pp == 0:
                continue
            used = np.array([(pp >> ii) & 1 for ii in range(num)], dtype=bool)
            relative = typical[used]/np.mean(typical[used])
            if not np.all(np.isfinite(relative) & (relative > 0)):
                relative = np.ones(used.sum())
            # Round to three significant figures for the cache
            relative = tuple(float(f"{rr:.3g}") for rr in relative)
            # For two images the statistics depend only on the mean variance; using unity helps the cache
            mean, factor = gaussianMinimumStatistics((1.0, 1.0) if len(relative) == 2 else relative)
            select = pattern == pp
            minimum[select] -= mean*np.sqrt(meanVariance[select])
            variance[select] = factor*meanVariance[select]
            if target is None or len(relative) < 2:
                continue
            targetRelative = target.typical/np.mean(typical[used])
            if not np.isfinite(targetRelative) or targetRelative <= 0:
                continue
            tailFactor[select] = minimumTailFactor(float(f"{targetRelative:.3g}"), relative)
        return minimum, variance, tailFactor

    def calculateReference(self, clean: Struct, index: int) -> Struct:
        """Calculate the image to subtract from an exposure to find its CRs

        For a median (``clean.useMedian``), this is the clean image, and each
        exposure contributes to it: asymptotically, the covariance between an
        exposure and the median is ``2/pi`` times the variance of the median.

        Otherwise, it is the debiased minimum of the *other* exposures. The
        difference between the exposure and the minimum of all the exposures
        is either zero or the difference from the minimum of the others, so
        the CRs are the same, but using the other exposures makes the
        difference image Gaussian, independent of the exposure (for a pair,
        it is just the difference of the two exposures), and correctly
        normalised whatever the variances of the exposures. The standard
        deviation of the difference is increased so that its upper tail is
        that of a Gaussian at 5 sigma (``tailFactor``; `minimumTailFactor`): the
        minimum has a heavier lower tail than a Gaussian with its variance,
        especially for exposures with very different variances (e.g.,
        different exposure times). Where none of the
        other exposures can be used, the reference is the exposure itself.
        The difference image should be clipped at zero: where the exposure
        is below the minimum of the others, it is not affected by a CR, but
        the difference has the negative imprint of any CR in the others,
        and the edges of that imprint would look like CRs.

        Parameters
        ----------
        clean : `lsst.pipe.base.Struct`
            Result of `calculateCleanImage`.
        index : `int`
            Index of the exposure.

        Returns
        -------
        image : `lsst.afw.image.MaskedImageF`
            Image to subtract (after scaling) from the exposure.
        covariance : `float` or `numpy.ndarray`
            Covariance between the (scaled) exposure and the reference, in
            units of the variance of the reference.
        tailFactor : `float` or `numpy.ndarray`
            Factor by which to multiply the standard deviation of the
            difference image for the CR search.
        clip : `bool`
            Clip the difference image at zero?
        """
        if clean.useMedian:
            # The exposure doesn't contribute to the median where it is excluded
            covariance = np.where(np.isfinite(clean.stack[index]), 2/np.pi, 0.0)
            return Struct(image=clean.image, covariance=covariance, tailFactor=1.0, clip=False)
        others = np.arange(len(clean.scales)) != index
        reference = MaskedImageF(clean.image.getDimensions())
        target = Struct(typical=clean.typical[index])
        image, variance, tailFactor = self.calculateDebiasedMinimum(
            clean.stack[others], clean.varStack[others], clean.typical[others], target
        )
        missing = ~np.isfinite(variance) & np.isfinite(clean.stack[index])
        image[missing] = clean.stack[index][missing]
        variance[missing] = 0.0
        reference.image.array[:] = image
        reference.variance.array[:] = variance
        reference.mask.array[:] = 0
        return Struct(image=reference, covariance=0.0, tailFactor=tailFactor, clip=True)

    def calculateCleanImageVariance(self, stack: np.ndarray, varStack: np.ndarray) -> np.ndarray:
        """Calculate the variance of the median of the images

        Parameters
        ----------
        stack : `numpy.ndarray`
            Rescaled image cube with shape (nImages, nRows, nCols).
        varStack : `numpy.ndarray`
            Rescaled variance cube with shape (nImages, nRows, nCols),
            already divided by the square of the flux scales; NaN values
            are ignored.

        Returns
        -------
        cleanVariance : `numpy.ndarray`
            Variance of the median: pi/2 times the variance of the
            inverse-variance weighted mean.
        """
        with np.errstate(divide="ignore", invalid="ignore"):
            invVar = np.where(varStack > 0, 1.0/varStack, 0.0)
        sumInvVar = np.sum(invVar, axis=0)
        cleanVariance = np.full(sumInvVar.shape, np.nan, dtype=np.float32)
        positive = sumInvVar > 0
        cleanVariance[positive] = (np.pi/2)/sumInvVar[positive]
        return cleanVariance

    def calculateChiRms(self, images: List["Exposure"], clean) -> float:
        """Estimate the RMS of the chi distribution between scaled exposures.

        This measures how well the variance planes describe the noise. For
        each consecutive pair of exposures, we compute

            chi = (I_k/s_k - I_{k+1}/s_{k+1}) / sqrt(V_k/s_k^2 + V_{k+1}/s_{k+1}^2),

        where ``s`` are the flux scales, ignoring pixels that are masked (in
        ``config.cleanMask``) in either exposure. The returned value is a
        robust RMS of all these chi values; if the variances were correct,
        it would be unity.

        To save time, we only use every ``config.statisticsRowStep``-th row,
        and work in single precision (as the images are): with the default
        of 8, that is still about 2 million pixels per pair, which determine
        the RMS to better than 0.1%.

        Parameters
        ----------
        images : `list` of `lsst.afw.image.Exposure`
            Input exposures (at least 2).
        clean : `lsst.pipe.base.Struct`
            Result of `calculateCleanImage`, expected to have a `scales`
            attribute containing the per-image flux scales.

        Returns
        -------
        rms : `float`
            Robust RMS of the chi distribution, in units where an ideal
            model would give chi ~ N(0, 1).
        """
        maskBits = images[0].mask.getPlaneBitMask(self.config.cleanMask)
        rows = slice(None, None, self.config.statisticsRowStep)
        scales = np.asarray(clean.scales, dtype=np.float32)  # A float64 scale would promote the images
        chiList = []
        for ii in range(len(images) - 1):
            exp1 = images[ii].getMaskedImage()
            exp2 = images[ii + 1].getMaskedImage()
            scale1 = scales[ii]
            scale2 = scales[ii + 1]
            varSum = exp1.variance.array[rows]/scale1**2 + exp2.variance.array[rows]/scale2**2
            good = np.isfinite(varSum) & (varSum > 0)
            good &= ((exp1.mask.array[rows] | exp2.mask.array[rows]) & maskBits) == 0
            with np.errstate(invalid="ignore", divide="ignore"):
                chi = (exp1.image.array[rows]/scale1 - exp2.image.array[rows]/scale2)/np.sqrt(varSum)
            chiList.append(chi[good])
        return robustRms(np.concatenate(chiList), nanSafe=True)

    # see below (median case)
    def getSaturationLevel(self, exposure: "Exposure") -> np.ndarray:
        """Return the saturation level of each pixel, in electrons

        ISR (``PfsAssembleCcdTask``) converts the image to electrons and
        resets the gains in the detector to unity, recording the original
        gains in the header (``PFS AMP<name> GAIN ORIG``). The amplifier
        saturation levels are in raw ADU, including the bias, so the result
        slightly overestimates the true saturation level.

        Parameters
        ----------
        exposure : `lsst.afw.image.Exposure`
            Exposure after ISR.

        Returns
        -------
        level : `numpy.ndarray`
            Saturation level of each pixel, in electrons; NaN where unknown.
        """
        level = np.full(exposure.image.array.shape, np.nan, dtype=float)
        detector = exposure.getDetector()
        if detector is None:
            return level
        metadata = exposure.getMetadata()
        x0, y0 = exposure.getXY0()
        for amp in detector:
            saturation = amp.getSaturation()
            if not np.isfinite(saturation):
                continue
            key = f"PFS AMP{amp.getName()} GAIN ORIG"
            gain = metadata.getScalar(key) if metadata.exists(key) else amp.getGain()
            box = amp.getBBox()
            level[box.getMinY() - y0:box.getMaxY() + 1 - y0, box.getMinX() - x0:box.getMaxX() + 1 - x0] = (
                saturation*gain
            )
        return level

    def findCosmicRays(
        self,
        image: "MaskedImage",
        psf: "Psf",
        clean: MaskedImageF,
        scale: float,
        rms: float,
        doSlowProtons: bool = False,
        saturatedAll: np.ndarray | None = None,
        saturationLevel: np.ndarray | None = None,
        covariance: float | np.ndarray = 0.0,
        tailFactor: float | np.ndarray = 1.0,
        clip: bool = False,
    ):
        """Find cosmic rays in an image.

        We subtract the clean image and then find cosmic rays in the residual.

        Parameters
        ----------
        image : `lsst.afw.image.MaskedImage`
            Image to find cosmic rays in.
        psf : `lsst.afw.detection.Psf`
            PSF model.
        clean : `lsst.afw.image.MaskedImageF`
            Cleaned image.
        scale : `float`
            Scaling factor to multiply the cleaned image by to match the
            input image.
        rms : `float`
            Scaling factor used to renormalise the variance so that the
            residuals are approximately chi-distributed with N(0, 1).
        doSlowProtons : `bool`, optional
            Also mask slow protons (see `findSlowProtons`)?
        saturatedAll : `numpy.ndarray` of `bool`, optional
            Pixels that are saturated in all the exposures. Pixels saturated
            in this image but not in all the exposures are candidate slow
            protons.
        saturationLevel : `numpy.ndarray`, optional
            Saturation level of each pixel, in electrons (see
            `getSaturationLevel`).
        covariance : `float` or `numpy.ndarray`, optional
            Covariance between the (scaled) image and the clean image, in
            units of the variance of the clean image.
        tailFactor : `float` or `numpy.ndarray`, optional
            Factor by which to multiply the standard deviation of the
            difference image for the CR search (see `calculateReference`).
        clip : `bool`, optional
            Clip the difference image at zero for the CR search (see
            `calculateReference`)? The mean of the clipped noise is then
            subtracted. Slow protons are found in the unclipped image.

        Returns
        -------
        ok : `bool`
            Was the search made? If more than ``config.maxSearchFraction``
            of the (unmasked) pixels of the difference image are above
            threshold, or
            the CR finder finds more than ``config.cosmicray.nCrPixelMax``
            CR pixels, the difference image can't be right (the search time
            grows steeply with the fraction, reaching hours when most of the
            image is flagged), so no CRs are found and the ``CR`` plane is
            left clear.
        """
        subtracted = MaskedImageF(image.image.clone(), image.mask, image.variance.clone())
        subtracted.image.array -= clean.image.array * scale
        subtracted.variance.array += clean.variance.array * scale ** 2 * (1 - 2*covariance)
        subtracted.variance.array *= rms ** 2

        search = subtracted
        if clip or np.any(np.asarray(tailFactor) != 1.0):
            search = MaskedImageF(subtracted.image.clone(), image.mask, subtracted.variance.clone())
        if clip:
            # Subtract the mean of the clipped Gaussian, as the CR finder assumes a background of zero
            np.maximum(search.image.array, 0.0, out=search.image.array)
            with np.errstate(invalid="ignore"):
                search.image.array -= np.sqrt(subtracted.variance.array/(2*np.pi))
        search.variance.array *= np.asarray(tailFactor)**2

        crBit = image.mask.getPlaneBitMask("CR")
        image.mask &= ~crBit

        with np.errstate(invalid="ignore"):
            sigma = np.sqrt(search.variance.array)
            usable = np.isfinite(search.image.array) & np.isfinite(sigma)
            usable &= (image.mask.array & image.mask.getPlaneBitMask(self.config.cleanMask)) == 0
            above = search.image.array[usable] > self.config.cosmicray.minSigma*sigma[usable]
        fraction = np.mean(above) if above.size > 0 else 0.0
        self.log.debug("%.3f%% of the difference image is above threshold", 100*fraction)
        if fraction > self.config.maxSearchFraction:
            self.log.warning("%.1f%% of the difference image is above threshold; not searching it for CRs",
                             100*fraction)
            return False
        try:
            cosmicrays = findCosmicRays(search, psf, 0.0, makePropertySet(self.config.cosmicray), True)
        except LengthError as exc:
            self.log.warning("CR search of the difference image failed: %s", exc)
            image.mask &= ~crBit
            return False

        num = 0
        numPixels = 0
        if cosmicrays is not None:
            setMaskFromFootprintList(image.mask, cosmicrays, crBit)
            num = len(cosmicrays)
            numPixels = np.sum((image.mask.array & crBit) != 0)

        self.log.info("Found %d cosmic rays (%d pixels)", num, numPixels)

        if doSlowProtons:
            isCR = (image.mask.array & crBit) != 0
            saturated = (image.mask.array & image.mask.getPlaneBitMask("SAT")) != 0
            if saturatedAll is not None:
                saturated &= ~saturatedAll
            protons = findSlowProtons(
                subtracted.image.array,
                subtracted.variance.array,
                isCR,
                self.config.slowProtonCoreThreshold,
                self.config.slowProtonLinkThreshold,
                self.config.slowProtonNSigma,
                self.config.slowProtonMaxLink,
                self.config.slowProtonGrow,
                clean=clean.image.array*scale,
                minContrast=self.config.slowProtonMinContrast,
                saturated=saturated,
                saturationLevel=saturationLevel,
            )
            image.mask.array[protons] |= crBit
            self.log.info("Masked %d additional pixels from slow protons", np.sum(protons & ~isCR))

        return True

    def findOverlaps(self, masks: List["Mask"]):
        """Find overlapping cosmic rays in a set of masks

        The cleaned image will still include cosmic rays if they are present in
        all the input images. To remove these, we find the pixels that are
        near identified cosmic rays in all images.

        Parameters
        ----------
        masks : `list` of `lsst.afw.image.Mask`
            Masks to find overlapping cosmic rays in.
        """
        num = len(masks)
        dims = masks[0].getDimensions()
        for mask in masks:
            if mask.getDimensions() != dims:
                raise ValueError("Masks must have the same dimensions")

        count = np.zeros((dims.getY(), dims.getX()), dtype=int)
        for mm in masks:
            mm = mm.clone()
            crBit = mm.getPlaneBitMask("CR")
            mm &= crBit
            growMasks(mm, self.config.grow, "CR", "CR")
            count[mm.array != 0] += 1

        select = (count == num)
        self.log.info("Found %d overlapping cosmic ray pixels", select.sum())
        for mm in masks:
            mm.array[select] |= mm.getPlaneBitMask("CR")


class ApplyCosmicRayMaskConnections(
    PipelineTaskConnections,
    dimensions=("instrument", "visit", "arm", "spectrograph"),
):
    inputExposure = InputConnection(
        name="postISRCCD",
        doc="Exposure to repair",
        storageClass="Exposure",
        dimensions=("instrument", "visit", "arm", "spectrograph"),
    )
    crMask = InputConnection(
        name="crMask",
        doc="Cosmic ray mask",
        storageClass="Mask",
        dimensions=("instrument", "visit", "arm", "spectrograph"),
    )
    outputExposure = OutputConnection(
        name="calexp",
        doc="Exposure with cosmic rays masked",
        storageClass="Exposure",
        dimensions=("instrument", "visit", "arm", "spectrograph"),
    )

    def __init__(self, *, config=None):
        super().__init__(config=config)
        if not config:
            return
        if not self.config.doApplyCrMask:
            self.prerequisiteInputs.remove("crMask")


class ApplyCosmicRayMaskConfig(PipelineTaskConfig, pipelineConnections=CosmicRayConnections):
    """Configuration for CosmicRayTask"""
    doApplyCrMask = Field(dtype=bool, default=True, doc="Apply cosmic-ray mask to input exposure?")


class ApplyCosmicRayMaskTask(PipelineTask):
    """Apply cosmic-ray mask to an exposure

    This task applies a cosmic-ray mask to an exposure. This is not usually
    something you want to do in a separate task (since it results in an extra
    copy of the image) but there are cases where it is useful (e.g., when you
    need an input for CalibCombineTask).
    """
    ConfigClass: ClassVar[Type[Config]] = ApplyCosmicRayMaskConfig
    config: ApplyCosmicRayMaskConfig

    def run(self, inputExposure: "Exposure", crMask: Mask | None = None) -> Struct:
        """Apply cosmic-ray mask"""
        if self.config.doApplyCrMask:
            if not crMask:
                raise ValueError("Cosmic-ray mask required but not provided")
            inputExposure.mask |= crMask
        return Struct(outputExposure=inputExposure)
