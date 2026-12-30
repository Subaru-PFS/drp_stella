from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from lsst.pex.config import Config, DictField, Field
from lsst.pipe.base import Struct, Task

from pfs.datamodel.pfsConfig import CobraCommand

if TYPE_CHECKING:
    from pfs.datamodel import PfsConfig, PfsThetaPhiFine, PfsThetaPhiHome, PfsThetaPhiModel
    from .datamodel.drp import PfsArm

__all__ = ("ThetaPhiCorrectionConfig", "ThetaPhiCorrectionTask", "isCobraHome")


def isCobraHome(
    pfsConfig: PfsConfig, homeTheta: np.ndarray, homePhi: np.ndarray, tolerance: float = 0.5
) -> np.ndarray:
    """Is each fiber's cobra in the cobraHome state (both arms against their hard stops)?

    The state is recognised by what the FPS did (the pfsConfig's ``cobraCommand``), not by the angles
    alone:  in the cobraHome state the fiber sits 60-70 microns off where its angles would put it.
    ``HOME_BOTH`` (DAMD-200) says so directly;  ``HOME`` doesn't say which arm went home, so for it we also
    require theta and phi to be at their home angles.  A pfsConfig written before DAMD_VER 6 has
    ``NOT_SET`` for every cobra;  for those we can only go by the angles.

    Parameters
    ----------
    pfsConfig : `pfs.datamodel.PfsConfig`
        Configuration of the fibers, in the order of interest.
    homeTheta, homePhi : `numpy.ndarray` of `float`
        Each fiber's home angles (degrees), in the same order.
    tolerance : `float`, optional
        How close (degrees) the angles must be to home for ``HOME`` and ``NOT_SET``.

    Returns
    -------
    isHome : `numpy.ndarray` of `bool`
        Is each fiber's cobra in the cobraHome state?
    """
    command = np.asarray(pfsConfig.cobraCommand)
    isHome = np.zeros(len(command), dtype=bool)
    homeBoth = getattr(CobraCommand, "HOME_BOTH", None)
    if homeBoth is not None:
        isHome |= command == homeBoth
    with np.errstate(invalid="ignore"):
        dTheta = np.abs((np.asarray(pfsConfig.cobraTheta) - homeTheta + 180) % 360 - 180)
        dPhi = np.abs(np.asarray(pfsConfig.cobraPhi) - homePhi)
        atHome = (dTheta < tolerance) & (dPhi < tolerance)
        isHome |= ((command == CobraCommand.HOME) | (command == CobraCommand.NOT_SET)) & atHome
    return isHome


class ThetaPhiCorrectionConfig(Config):
    """Configuration for ThetaPhiCorrectionTask"""

    homeTolerance = Field(
        dtype=float,
        default=0.5,
        doc="How close (degrees) a cobra commanded HOME (or NOT_SET) must be to its home angles to be "
            "cobraHome",
    )
    armAlias = DictField(
        keytype=str,
        itemtype=str,
        default={"m": "r"},
        doc="Arm whose alpha to use for an arm that has none of its own",
    )
    doFine = Field(dtype=bool, default=True, doc="Apply the fine layer (if provided)?")
    doSkyCorrection = Field(
        dtype=bool,
        default=True,
        doc="Apply the model's polynomial across the PFI (gamma) to spectra of the sky?  It's what any "
            "screen correction leaves of the sky's level relative to the quartz",
    )


class ThetaPhiCorrectionTask(Task):
    """Correct each fiber's throughput for the position of its cobra

    The fiberNorms are measured with the cobras at home, so a fiber anywhere else is corrected by
    ``corrThetaPhi`` (the smooth model, `pfs.datamodel.PfsThetaPhiModel`, with the run's cobraHome offset,
    `pfs.datamodel.PfsThetaPhiHome`) times ``corrFine`` (each fiber's
    fine structure, `pfs.datamodel.PfsThetaPhiFine`);  both are 1 in the cobraHome state.  A spectrum of
    the sky is also corrected by ``corrSky``, the model's polynomial across the PFI in the sky's level
    relative to the quartz (whatever the cobra state).  This task calculates the factors;  `PfiCorrectionTask`
    applies them along with its own terms, and records the total.
    """

    ConfigClass = ThetaPhiCorrectionConfig
    _DefaultName = "thetaPhiCorrection"

    config: ThetaPhiCorrectionConfig

    def run(
        self,
        pfsArm: PfsArm,
        pfsConfig: PfsConfig,
        thetaPhiModel: PfsThetaPhiModel,
        thetaPhiHome: PfsThetaPhiHome,
        thetaPhiFine: PfsThetaPhiFine | None,
        arm: str,
        isSky: bool = False,
    ) -> Struct:
        """Calculate the corrections for the fibers of a pfsArm

        Parameters
        ----------
        pfsArm : `pfs.datamodel.drp.PfsArm`
            Spectra to correct (used for their fiberIds;  not modified).
        pfsConfig : `pfs.datamodel.PfsConfig`
            Configuration of the fibers on the focal plane.
        thetaPhiModel : `pfs.datamodel.PfsThetaPhiModel`
            The smooth model.
        thetaPhiHome : `pfs.datamodel.PfsThetaPhiHome`
            The cobraHome offset (delta) for the run of the observation;  must have been measured against
            ``thetaPhiModel``.
        thetaPhiFine : `pfs.datamodel.PfsThetaPhiFine`, optional
            Each fiber's fine structure, for this arm;  must have been fitted against ``thetaPhiModel``.
        arm : `str`
            Arm of the spectra (selects alpha;  see ``armAlias``).
        isSky : `bool`, optional
            Are the spectra of the sky (rather than of a lamp)?  If so, and ``doSkyCorrection``,
            ``corrSky`` is applied.

        Returns
        -------
        factor : `numpy.ndarray` of `float`
            The product of the factors for each fiber of ``pfsArm``;  1 where it can't be calculated (no
            usable smooth model, no delta, or no angles), so that the fiber keeps its other corrections.
        corrThetaPhi, corrFine, corrSky : `numpy.ndarray` of `float`
            The three factors;  NaN where they can't be calculated (``corrSky`` is 1 unless applied).
        isCobraHome : `numpy.ndarray` of `bool`
            Was each fiber's cobra in the cobraHome state?
        noCorrection : `numpy.ndarray` of `bool`
            Fibers for which the factor couldn't be calculated (and is set to 1).
        """
        pfsConfig = pfsConfig.select(fiberId=pfsArm.fiberId)
        fiberId = pfsConfig.fiberId
        homeTheta, homePhi = thetaPhiModel.getHomeAngles(fiberId)
        isHome = isCobraHome(pfsConfig, homeTheta, homePhi, self.config.homeTolerance)
        self.metadata["numCobraHome"] = int(isHome.sum())

        if arm not in thetaPhiModel.alpha and arm in self.config.armAlias:
            self.log.info("Using arm %s's theta/phi model for arm %s", self.config.armAlias[arm], arm)
            arm = self.config.armAlias[arm]
        if arm not in thetaPhiModel.alpha:
            self.log.warning(
                "No theta/phi model for arm %s (only %s);  not correcting", arm, sorted(thetaPhiModel.alpha)
            )
            ones = np.ones(len(fiberId))
            nans = np.full(len(fiberId), np.nan)
            self.metadata["numNoCorrection"] = len(fiberId)
            return Struct(
                factor=ones, corrThetaPhi=nans, corrFine=nans.copy(), corrSky=nans.copy(), isCobraHome=isHome,
                noCorrection=np.ones(len(fiberId), dtype=bool),
            )

        theta = np.asarray(pfsConfig.cobraTheta, dtype=float)
        phi = np.asarray(pfsConfig.cobraPhi, dtype=float)
        corrThetaPhi = thetaPhiModel.getCorrection(fiberId, theta, phi, arm, isHome, thetaPhiHome)
        corrFine = np.ones(len(fiberId))
        if self.config.doFine and thetaPhiFine is not None:
            thetaPhiFine.checkSmoothModel(thetaPhiModel)
            if thetaPhiFine.arm is not None and thetaPhiFine.arm != arm:
                raise RuntimeError(f"thetaPhiFine is for arm {thetaPhiFine.arm}, not {arm}")
            corrFine = thetaPhiFine.getCorrection(fiberId, theta, phi, isHome)

        corrSky = np.ones(len(fiberId))
        if isSky and self.config.doSkyCorrection:
            xy = np.asarray(pfsConfig.pfiCenter, dtype=float)
            corrSky = thetaPhiModel.getSkyCorrection(xy[:, 0], xy[:, 1], arm)

        factor = corrThetaPhi*corrFine*corrSky
        noCorrection = ~np.isfinite(factor)
        self.log.info(
            "theta/phi correction: %.4f +/- %.4f (%d fibers;  %d cobraHome;  %d not corrected)",
            np.nanmean(factor), np.nanstd(factor), len(factor), isHome.sum(), noCorrection.sum(),
        )
        self.metadata["numNoCorrection"] = int(noCorrection.sum())
        factor[noCorrection] = 1.0
        return Struct(
            factor=factor, corrThetaPhi=corrThetaPhi, corrFine=corrFine, corrSky=corrSky, isCobraHome=isHome,
            noCorrection=noCorrection,
        )
