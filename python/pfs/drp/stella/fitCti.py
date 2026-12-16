"""Fit charge-transfer inefficiency (CTI) trap models to arc-ladder centroid shifts

The trap models (`lsst.obs.pfs.cti.TrapModel`) are fit to the centroid shifts
of the arc-ladder lines measured by `pfs.drp.stella.ctiLadder.MeasureCtiLadderTask`.
The release time (tau) and power-law index (beta) of each trap species are
shared by the amplifiers of a CCD type (b or r; or of each CCD, with
``perDevice``), and the density of each species is fit for each amplifier.

The shift of each measurement is predicted by reading the line out through the
traps: the line in the fainter exposure is modelled by its stamp in the
reference (bright, so effectively noiseless) exposure, less its background,
scaled by the exposures' flux ratio, plus the fainter stamp's background
(which partly fills the traps). Simulating the observed faint stamps instead
would under-predict the shifts: their read noise would appear to fill traps
that were really empty. The shifts are taken to be linear in each species'
density, so they are predicted once for each (tau, beta) on a grid, and the
densities follow by linear least squares.

The result (``ctiParams``) is in the format read by
`lsst.obs.pfs.ctiCorrection.readCtiModels`, for the ISR correction.
"""

from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

import numpy as np
from astropy.table import Table
from scipy.ndimage import median_filter

from lsst.obs.pfs.cti import TrapModel
from lsst.obs.pfs.ctiCorrection import ctiDeviceName
from lsst.pex.config import ChoiceField, Field, ListField
from lsst.pipe.base import (
    PipelineTask,
    PipelineTaskConfig,
    PipelineTaskConnections,
    QuantumContext,
    Struct,
)
from lsst.pipe.base.connectionTypes import Input as InputConnection
from lsst.pipe.base.connectionTypes import Output as OutputConnection
from lsst.pipe.base.connections import InputQuantizedConnection, OutputQuantizedConnection

from .ctiLadder import STAMP_HALF_ROWS, SUM_HALF_COLUMNS, TRACE_HALF, centroid1d, processStamps

__all__ = ("FitCtiConfig", "FitCtiTask")


class FitCtiConnections(PipelineTaskConnections, dimensions=("instrument",)):
    """Connections for FitCtiTask"""

    ladders = InputConnection(
        name="ctiLadder",
        doc="Arc-ladder centroid shifts, with the line stamps",
        storageClass="ArrowAstropy",
        dimensions=("instrument", "arm", "spectrograph"),
        multiple=True,
    )
    ctiParams = OutputConnection(
        name="ctiParams",
        doc="CTI trap models, for the ISR correction",
        storageClass="StructuredDataDict",
        dimensions=("instrument",),
    )
    summary = OutputConnection(
        name="ctiFitSummary",
        doc="Median centroid shifts before and after the correction, by device, row and flux",
        storageClass="ArrowAstropy",
        dimensions=("instrument",),
    )


class FitCtiConfig(PipelineTaskConfig, pipelineConnections=FitCtiConnections):
    """Configuration for FitCtiTask"""

    tau = ListField(
        dtype=float,
        default=[0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0],
        doc="Release times (transfers) to scan",
    )
    beta = ListField(
        dtype=float,
        default=[0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7],
        doc="Power-law indices of the traps reachable with packet size to scan",
    )
    numSpecies = ChoiceField(
        dtype=int, default=1, allowed={1: "One trap species", 2: "Two trap species"}, doc="Trap species"
    )
    threshold = Field(
        dtype=float,
        default=10.0,
        doc="Packet size (electrons) below which no traps are reachable. The ladders don't constrain "
        "the response to smaller packets, and with the threshold the correction is insensitive to read "
        "noise in empty pixels (which would otherwise appear to fill the traps).",
    )
    chargeScale = Field(
        dtype=float, default=1000.0, doc="Packet size (electrons) at which the density applies"
    )
    numExpress = Field(dtype=int, default=5, doc="Number of express blocks")
    perDevice = Field(dtype=bool, default=False, doc="Fit tau and beta for each CCD, rather than CCD type?")
    referenceDensity = Field(
        dtype=float, default=3.0e-3, doc="Density at which the shifts are predicted (they scale linearly)"
    )
    simBefore = Field(
        dtype=int, default=25, doc="Rows read before a line that are simulated (the first sets the traps)"
    )
    simAfter = Field(dtype=int, default=12, doc="Rows read after a line that can affect its centroid")
    brightFlux = Field(
        dtype=float, default=1.0e4, doc="Lines brighter than this have negligible CTI shifts (electrons)"
    )
    minBrightLines = Field(dtype=int, default=10, doc="Bright lines needed to assess an exposure's quality")
    maxVisitOffset = Field(
        dtype=float,
        default=0.03,
        doc="Median shift of bright lines above which an exposure is rejected (pix)",
    )
    maxVisitScatter = Field(
        dtype=float,
        default=0.05,
        doc="Robust scatter of bright-line shifts above which an exposure is rejected (pix)",
    )
    brokenOffset = Field(
        dtype=float,
        default=0.3,
        doc="Median shift of bright lines in an exposure above which the whole ladder is rejected (pix)",
    )
    maxErrorScale = Field(
        dtype=float,
        default=10.0,
        doc="Ladders whose bright-line shifts are this many times their errors are rejected",
    )
    minFlux = Field(dtype=float, default=100.0, doc="Minimum line flux (electrons)")
    maxShift = Field(dtype=float, default=0.5, doc="Larger shifts are mismatches (pix)")
    clip = Field(dtype=float, default=10.0, doc="Shifts larger than this (sigma) are rejected")
    templateFlux = Field(
        dtype=float,
        default=3000.0,
        doc="Lines brighter than this (electrons) give the flux ratio of a pair of exposures",
    )
    minTemplateLines = Field(
        dtype=int,
        default=5,
        doc="Lines needed for the flux ratio of a pair of exposures (else the line's own ratio is used)",
    )
    summaryFluxEdges = ListField(
        dtype=float,
        default=[100, 300, 1000, 3000, 1.0e4, 1.0e6],
        doc="Flux bin edges for the summary (electrons)",
    )
    summaryRowEdges = ListField(dtype=int, default=[0, 2000, 3000, 4200], doc="Row bin edges for the summary")
    minSummary = Field(dtype=int, default=20, doc="Minimum number of measurements in a summary bin")


class LadderData:
    """Measurements of a single ladder, prepared for fitting

    Parameters
    ----------
    table : `astropy.table.Table`
        Measurements of the ladder (selected).
    device : `str`
        Name of the CCD.
    """

    def __init__(self, table: Table, device: str):
        self.device = device
        self.name = str(table["ladder"][0])
        self.amp = np.asarray(table["amp"], dtype=int)
        self.shift = np.asarray(table["shift"], dtype=float)
        self.sigma = np.asarray(table["sigma"], dtype=float)
        self.flux = np.asarray(table["flux"], dtype=float)
        self.row = np.asarray(table["row"], dtype=int)
        self.transfers = np.asarray(table["stampTransfers"], dtype=float)
        self.maxTransfers = np.asarray(table["maxTransfers"], dtype=float)
        self.flip = np.asarray(table["flip"], dtype=bool)
        self.scale = np.asarray(table["templateScale"], dtype=float)

        centre = table["stamp"].shape[2] // 2
        columns = slice(centre - SUM_HALF_COLUMNS, centre + SUM_HALF_COLUMNS + 1)
        stampColumns = np.asarray(table["stamp"], dtype=float)[:, :, columns]
        refColumns = np.asarray(table["refStamp"], dtype=float)[:, :, columns]
        self.measBackground = np.median(stampColumns, axis=(1, 2))
        refBackground = np.median(refColumns, axis=(1, 2))

        # The reference stamps, without duplicates
        _, self.refUnique, self.refInverse = np.unique(
            np.asarray(table["lineId"]), return_index=True, return_inverse=True
        )
        self.refColumns = refColumns[self.refUnique]
        refSpectra = self.refColumns.sum(axis=2)
        self.refTraces = median_filter(refSpectra, size=(1, 2 * TRACE_HALF + 1), mode="nearest")

        # Templates for the measurements: the reference stamp, less its background, scaled by the exposures'
        # flux ratio, plus the measurement's background; and likewise for the traces
        scale = self.scale[:, None, None]
        measBackground = self.measBackground[:, None, None]
        self.templates = (refColumns - refBackground[:, None, None]) * scale + measBackground
        numColumns = refColumns.shape[2]
        refTraces = self.refTraces[self.refInverse]
        self.templateTraces = (refTraces - numColumns * refBackground[:, None]) * self.scale[:, None]
        self.templateTraces += numColumns * self.measBackground[:, None]

    def __len__(self) -> int:
        return len(self.shift)


class FitCtiTask(PipelineTask):
    """Fit CTI trap models to arc-ladder centroid shifts"""

    ConfigClass = FitCtiConfig
    _DefaultName = "fitCti"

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
        ladders = {}
        for ref in inputRefs.ladders:
            ladders[(ref.dataId["arm"], ref.dataId["spectrograph"])] = butler.get(ref)
        outputs = self.run(ladders)
        butler.put(outputs, outputRefs)

    def run(self, ladders: Dict[Tuple[str, int], Table]) -> Struct:
        """Fit trap models to the ladders

        Parameters
        ----------
        ladders : `dict` [`tuple` [`str`, `int`]: `astropy.table.Table`]
            Ladder measurements, indexed by arm and spectrograph.

        Returns
        -------
        ctiParams : `dict`
            CTI trap models, in the format read by
            `lsst.obs.pfs.ctiCorrection.readCtiModels`.
        summary : `astropy.table.Table`
            Median centroid shifts before and after the correction, by device,
            row and flux.
        """
        data: Dict[str, List[LadderData]] = defaultdict(list)
        for (arm, spectrograph), table in sorted(ladders.items()):
            device = ctiDeviceName(f"{arm}{spectrograph}")
            for name in sorted(set(table["ladder"])):
                selected = self.selectLadder(table[table["ladder"] == name], f"{arm}{spectrograph} {name}")
                if selected is not None and len(selected) > 0:
                    data[device].append(LadderData(selected, device))
        if not data:
            raise RuntimeError("No usable ladder measurements")

        groups: Dict[str, List[str]] = defaultdict(list)
        for device in sorted(data):
            groups[device if self.config.perDevice else device[0]].append(device)

        params = dict(
            description="PFS CTI trap models (drp_stella FitCtiTask: arc-ladder centroid shifts)",
            chargeScale=self.config.chargeScale,
            numExpress=self.config.numExpress,
            transfers="row (parallel) index in readout order of the raw amp segment, "
            "counting rows read before the data region",
            order="correct serial, then parallel",
            devices={},
        )
        summaries = []
        for group, devices in groups.items():
            groupData = {device: data[device] for device in devices}
            params["devices"].update(self.fitGroup(group, groupData))
            for device in devices:
                summaries += self.summarize(device, data[device], params["devices"][device]["parallel"])
        summary = Table(rows=summaries) if summaries else Table()
        return Struct(ctiParams=params, summary=summary)

    def selectLadder(self, table: Table, name: str) -> Table:
        """Select the measurements of a ladder to fit, and scale their errors

        Exposures whose bright lines (whose CTI shifts are small) are offset
        or scattered are rejected, and the errors are scaled by the robust
        scatter of the normalised shifts of bright lines, if above unity. The
        flux ratio of each pair of exposures (``templateScale``) is the
        median ratio of the fluxes of lines brighter than ``templateFlux`` (or,
        with too few, each line's own flux ratio).

        Parameters
        ----------
        table : `astropy.table.Table`
            Measurements of a single ladder.
        name : `str`
            Name of the ladder, for logging.

        Returns
        -------
        selected : `astropy.table.Table` or `None`
            Selected measurements, with ``sigma`` scaled and ``templateScale``
            added; or `None` if the ladder is rejected.
        """
        config = self.config
        shift = np.asarray(table["shift"], dtype=float)
        sigma = np.asarray(table["sigma"], dtype=float)
        flux = np.asarray(table["flux"], dtype=float)
        refFlux = np.asarray(table["refFlux"], dtype=float)
        visit = np.asarray(table["visit"])
        refVisit = np.asarray(table["referenceVisit"])
        finite = np.isfinite(shift)

        veryBright = (flux > config.brightFlux) & (refFlux > config.brightFlux) & finite
        badVisits = []
        for vv in np.unique(visit):
            select = veryBright & (visit == vv)
            if select.sum() < config.minBrightLines:
                continue
            offset = np.median(shift[select])
            scatter = 1.4826 * np.median(np.abs(shift[select] - offset))
            if abs(offset) > config.brokenOffset:
                self.log.warning(
                    "%s: rejecting the whole ladder (visit %d offset %+.3f pix)", name, vv, offset
                )
                return None
            if abs(offset) > config.maxVisitOffset or scatter > config.maxVisitScatter:
                badVisits.append(vv)
                self.log.warning(
                    "%s: rejecting visit %d: bright lines offset %+.3f pix, scatter %.3f pix (%d lines)",
                    name,
                    vv,
                    offset,
                    scatter,
                    select.sum(),
                )
        good = ~np.isin(visit, badVisits)

        bright = good & (flux > config.brightFlux / 3) & (refFlux > config.brightFlux / 3) & finite
        scale = 1.4826 * np.median(np.abs(shift[bright] / sigma[bright])) if bright.sum() > 20 else 1.0
        if scale > config.maxErrorScale:
            self.log.warning("%s: rejecting the whole ladder (bright-line shifts %.1f x errors)", name, scale)
            return None
        sigma = sigma * max(scale, 1.0)

        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = flux / refFlux
            use = (
                good
                & finite
                & (flux > config.minFlux)
                & (np.abs(shift) < config.maxShift)
                & (np.abs(shift / sigma) < config.clip)
            )
        templateScale = ratio.copy()
        brightPair = good & (flux > config.templateFlux) & np.isfinite(ratio) & (ratio > 0)
        for mv, rv in set(zip(visit, refVisit)):
            pair = (visit == mv) & (refVisit == rv)
            if (pair & brightPair).sum() >= config.minTemplateLines:
                templateScale[pair] = np.median(ratio[pair & brightPair])

        selected = table[use]
        selected["sigma"] = sigma[use]
        selected["templateScale"] = templateScale[use]
        self.log.info("%s: %d of %d measurements, error scale %.2f", name, use.sum(), len(table), scale)
        return selected

    def simulatedCentroids(
        self,
        columns: np.ndarray,
        transfers: np.ndarray,
        flip: np.ndarray,
        maxTransfers: np.ndarray,
        traces: np.ndarray,
        model: TrapModel,
    ) -> np.ndarray:
        """Centroids of stamps after readout through the traps

        Only the rows that can affect the centroid are simulated: ``simBefore``
        rows read before the line (whose first row sets the initial trap
        occupancy) to ``simAfter`` rows read after it.

        Parameters
        ----------
        columns : `numpy.ndarray`, shape ``(N, rows, columns)``
            Stamps (the columns summed for the spectrum).
        transfers : `numpy.ndarray`, shape ``(N, rows)``
            Number of transfers of each row.
        flip : `numpy.ndarray` of `bool`, shape ``(N,)``
            Is the amplifier read out at the top?
        maxTransfers : `numpy.ndarray`, shape ``(N,)``
            Number of transfers of the amplifier.
        traces : `numpy.ndarray`, shape ``(N, rows)``
            Traces (continuum) to subtract from the spectra.
        model : `lsst.obs.pfs.cti.TrapModel`
            Trap model.

        Returns
        -------
        centroids : `numpy.ndarray`, shape ``(N,)``
            Centroids (rows relative to the middle of the stamps).
        """
        middle = STAMP_HALF_ROWS
        simBefore, simAfter = self.config.simBefore, self.config.simAfter
        spectra = columns.sum(axis=2)
        for flipped in (False, True):
            select = flip == flipped
            if not select.any():
                continue
            lo, hi = (
                (middle - simAfter, middle + simBefore + 1)
                if flipped
                else (middle - simBefore, middle + simAfter + 1)
            )
            processed = processStamps(
                columns[select, lo:hi, :], transfers[select, lo:hi], flip[select], model, maxTransfers[select]
            )
            spectra[np.ix_(select, np.arange(lo, hi))] = processed.sum(axis=2)
        return centroid1d(spectra, middle, traces)

    def predictShifts(self, ladder: LadderData, model: TrapModel) -> np.ndarray:
        """Centroid shift of each measurement of a ladder caused by the traps

        Parameters
        ----------
        ladder : `LadderData`
            Ladder measurements.
        model : `lsst.obs.pfs.cti.TrapModel`
            Trap model.

        Returns
        -------
        shifts : `numpy.ndarray`
            Predicted centroid shift of each measurement (pix).
        """
        unique = ladder.refUnique
        refCentroid = self.simulatedCentroids(
            ladder.refColumns,
            ladder.transfers[unique],
            ladder.flip[unique],
            ladder.maxTransfers[unique],
            ladder.refTraces,
            model,
        )
        templateCentroid = self.simulatedCentroids(
            ladder.templates, ladder.transfers, ladder.flip, ladder.maxTransfers, ladder.templateTraces, model
        )
        return np.nan_to_num(templateCentroid - refCentroid[ladder.refInverse])  # failed: no shift

    def makeModel(self, density: Sequence[float], tau: Sequence[float], beta: Sequence[float]) -> TrapModel:
        """Make a trap model"""
        return TrapModel(
            np.array(density, dtype=float),
            np.array(tau, dtype=float),
            np.array(beta, dtype=float),
            self.config.threshold,
            self.config.chargeScale,
            self.config.numExpress,
        )

    def fitGroup(self, group: str, data: Dict[str, List[LadderData]]) -> Dict[str, dict]:
        """Fit the trap models of a group of devices sharing tau and beta

        Parameters
        ----------
        group : `str`
            Name of the group.
        data : `dict` [`str`: `list` of `LadderData`]
            Ladders of each device in the group.

        Returns
        -------
        params : `dict` [`str`: `dict`]
            Trap model parameters of each device, in the format read by
            `lsst.obs.pfs.ctiCorrection.readCtiModels`. The predicted shifts
            of each ladder are attached to it (``predicted``).
        """
        config = self.config
        grid = [(tau, beta) for tau in config.tau for beta in config.beta]
        self.log.info("Fitting %s (%s): %d (tau, beta) grid points", group, ", ".join(data), len(grid))

        # Predicted shifts at the reference density for each grid point: (grid, N) for each ladder
        for ladders in data.values():
            for ladder in ladders:
                ladder.predicted = np.zeros((len(grid), len(ladder)))
        for ii, (tau, beta) in enumerate(grid):
            model = self.makeModel([config.referenceDensity], [tau], [beta])
            for ladders in data.values():
                for ladder in ladders:
                    ladder.predicted[ii] = self.predictShifts(ladder, model)

        # Normal equations for each (device, amp)
        normal = {}
        for device, ladders in data.items():
            for amp in sorted(set(np.concatenate([ladder.amp for ladder in ladders]))):
                predicted = np.concatenate(
                    [ladder.predicted[:, ladder.amp == amp] for ladder in ladders], axis=1
                )
                measured = np.concatenate([ladder.shift[ladder.amp == amp] for ladder in ladders])
                error = np.concatenate([ladder.sigma[ladder.amp == amp] for ladder in ladders])
                weight = 1.0 / error**2
                normal[(device, int(amp))] = (
                    (predicted * weight) @ predicted.T,
                    predicted @ (weight * measured),
                    float(np.sum(weight * measured**2)),
                    len(measured),
                )
        zero = sum(nn[2] for nn in normal.values())

        def evaluate(choice: List[int]) -> Tuple[float, Dict[Tuple[str, int], np.ndarray]]:
            total = 0.0
            densities = {}
            for key, (gram, vector, constant, _) in normal.items():
                dens, value = bestDensities(gram[np.ix_(choice, choice)], vector[choice])
                densities[key] = dens * config.referenceDensity
                total += constant + value
            return total, densities

        singles = sorted((evaluate([ii])[0], ii) for ii in range(len(grid)))
        self.log.info("No traps: chi^2=%.1f", zero)
        for value, ii in singles[:5]:
            self.log.info("1 species (tau, beta) = (%g, %g): chi^2=%.1f", *grid[ii], value)
        best = (singles[0][0], [singles[0][1]])
        if config.numSpecies == 2:
            pairs = sorted(
                (evaluate([ii, jj])[0], ii, jj) for ii in range(len(grid)) for jj in range(ii + 1, len(grid))
            )
            for value, ii, jj in pairs[:10]:
                self.log.info(
                    "2 species (tau, beta) = (%g, %g) + (%g, %g): chi^2=%.1f", *grid[ii], *grid[jj], value
                )
            best = (pairs[0][0], [pairs[0][1], pairs[0][2]])
        total, choice = best
        _, densities = evaluate(choice)
        tau = [grid[ii][0] for ii in choice]
        beta = [grid[ii][1] for ii in choice]
        self.log.info("Best: tau=%s beta=%s chi^2=%.1f (no traps: %.1f)", tau, beta, total, zero)

        params = {}
        for device, ladders in data.items():
            params[device] = dict(
                parallel=dict(
                    tau=tau,
                    beta=beta,
                    threshold=config.threshold,
                    group=group,
                    deltaChi2=zero - total,
                    apply=True,
                    amps={},
                )
            )
        for (device, amp), (gram, vector, constant, number) in normal.items():
            dens = densities[(device, amp)]
            relative = dens / config.referenceDensity
            sub = np.ix_(choice, choice)
            chi2 = constant + float(relative @ gram[sub] @ relative - 2 * vector[choice] @ relative)
            params[device]["parallel"]["amps"][str(amp)] = dict(
                density=[float(dd) for dd in dens], deltaChi2=constant - chi2, numMeasurements=number
            )
            self.log.info(
                "%s amp %d: density %s; chi^2=%.1f/%d (no traps: %.1f)",
                device,
                amp,
                ", ".join(f"{dd:.3e}" for dd in dens),
                chi2,
                number,
                constant,
            )
        # Predicted shifts of the best model
        for device, ladders in data.items():
            for ladder in ladders:
                relative = np.array([densities[(device, int(amp))] for amp in ladder.amp])
                relative /= config.referenceDensity
                ladder.best = np.sum(relative.T * ladder.predicted[choice], axis=0)
        return params

    def summarize(self, device: str, ladders: List[LadderData], params: dict) -> List[dict]:
        """Summarize the centroid shifts before and after the correction

        Parameters
        ----------
        device : `str`
            Name of the CCD.
        ladders : `list` of `LadderData`
            Ladders of the device, with the predicted shifts of the best model
            (``best``).
        params : `dict`
            Parallel trap model parameters of the device.

        Returns
        -------
        rows : `list` of `dict`
            Median shift before and after the correction (with its error) for
            each bin of row and flux.
        """
        config = self.config
        row = np.concatenate([ladder.row for ladder in ladders])
        flux = np.concatenate([ladder.flux for ladder in ladders])
        raw = np.concatenate([ladder.shift for ladder in ladders])
        corrected = raw - np.concatenate([ladder.best for ladder in ladders])
        rows = []
        self.log.info("%s: median shift raw -> corrected (pix)", device)
        for rowLow, rowHigh in zip(config.summaryRowEdges[:-1], config.summaryRowEdges[1:]):
            text = []
            for fluxLow, fluxHigh in zip(config.summaryFluxEdges[:-1], config.summaryFluxEdges[1:]):
                select = (row >= rowLow) & (row < rowHigh) & (flux >= fluxLow) & (flux < fluxHigh)
                num = int(select.sum())
                if num < config.minSummary:
                    continue
                error = 1.2533 * np.std(corrected[select]) / np.sqrt(num)
                rows.append(
                    dict(
                        device=device,
                        rowMin=rowLow,
                        rowMax=rowHigh,
                        fluxMin=fluxLow,
                        fluxMax=fluxHigh,
                        num=num,
                        raw=float(np.median(raw[select])),
                        corrected=float(np.median(corrected[select])),
                        correctedErr=float(error),
                    )
                )
                text.append(
                    f"{fluxLow:g}-{fluxHigh:g} e-: {rows[-1]['raw']:+.3f} -> {rows[-1]['corrected']:+.3f}"
                    f"±{error:.3f}"
                )
            if text:
                self.log.info("  rows %d-%d: %s", rowLow, rowHigh, "; ".join(text))
        return rows


def bestDensities(gram: np.ndarray, vector: np.ndarray) -> Tuple[np.ndarray, float]:
    """Non-negative minimum of d^T G d - 2 b^T d for one or two species

    Parameters
    ----------
    gram : `numpy.ndarray`, shape ``(M, M)``
        Gram matrix of the predicted shifts.
    vector : `numpy.ndarray`, shape ``(M,)``
        Projection of the measured shifts on the predicted shifts.

    Returns
    -------
    densities : `numpy.ndarray`, shape ``(M,)``
        Densities, in units of the reference density.
    value : `float`
        Minimum of the quadratic form.
    """
    size = len(vector)
    candidates = [np.zeros(size)]
    for ii in range(size):
        trial = np.zeros(size)
        if gram[ii, ii] > 0:
            trial[ii] = max(vector[ii] / gram[ii, ii], 0.0)
        candidates.append(trial)
    if size > 1:
        try:
            trial = np.linalg.solve(gram, vector)
            if np.all(trial >= 0):
                candidates.append(trial)
        except np.linalg.LinAlgError:
            pass
    values = [float(cc @ gram @ cc - 2 * vector @ cc) for cc in candidates]
    best = int(np.argmin(values))
    return candidates[best], values[best]
