"""Analytic and synthetic-visit tests for H4RG persistence inference."""

from types import SimpleNamespace
from unittest.mock import Mock

from astropy.time import Time, TimeDelta
import numpy as np

import lsst.utils.tests
from pfs.drp.stella.tests.utils import runTests

from pfs.datamodel.identity import Identity
from pfs.datamodel.masks import MaskHelper
from pfs.datamodel.h4Persistence1D import H4Persistence1D, SpatialProfile, TrapComponent
from pfs.drp.stella.datamodel.drp import PfsArm
from pfs.drp.stella.datamodel.h4Persistence1D import H4Persistence1DBasicModel
from pfs.drp.stella.inferPersistence1D import InferPersistence1DTask

IncidentFlux = tuple[float, float, np.ndarray[tuple[int, int], np.dtype[np.float64]]]
"""Tuple of (start time, duration, incident flux rate)
"""


def makeModel() -> H4Persistence1DBasicModel:
    """Make a small model with distinct fiber and trap-component profiles.

    Returns
    -------
    model : `pfs.drp.stella.datamodel.h4Persistence1D.H4Persistence1DBasicModel`
        Persistence model.
    """
    components = [
        TrapComponent(fraction=0.01, tau=30.0, fMid=0.0, fractionErr=0.001),
        TrapComponent(fraction=0.02, tau=100.0, fMid=0.4, fractionErr=0.002),
        TrapComponent(fraction=0.03, tau=500.0, fMid=1.0, fractionErr=0.003),
    ]
    fiberId = np.array([3, 11], dtype=np.int32)
    # Constant along wavelength so median filtering leaves the signal unchanged.
    profile = np.array([[0.8, 1.2, 0.9], [1.3, 0.6, 1.1]])[:, None, :]
    profile = np.repeat(profile, 7, axis=1)
    return H4Persistence1DBasicModel(
        components=components,
        spatialProfile=SpatialProfile(fiberId, profile),
    )


def makeSequence() -> list[IncidentFlux]:
    """Make tuples of (start time, duration, incident flux rate).

    Returns
    -------
    sequence : `list` [`IncidentFlux`]
        Sequence of incident fluxes.
    """
    return [
        (0.0, 20.0, np.repeat([[100.0], [60.0]], 7, axis=1)),
        (35.0, 12.0, np.zeros((2, 7))),
        (80.0, 30.0, np.repeat([[25.0], [80.0]], 7, axis=1)),
        (130.0, 17.0, np.zeros((2, 7))),
    ]


def analyticCharge(
    model: H4Persistence1DBasicModel, history: list[IncidentFlux], time: float
) -> np.ndarray[tuple[int, int], np.dtype[np.floating]]:
    """Superpose independent illumination histories using TrapComponent.charge.

    No call to step() or releasedCharge() is made in this reference calculation.
    Linearity in incident flux permits evaluation at unit flux first.

    Parameters
    ----------
    model : `pfs.drp.stella.datamodel.h4Persistence1D.H4Persistence1DBasicModel`
        Persistence model.
    history : `list` [`IncidentFlux`]
        Sequence of incident fluxes.
    time : float
        Current time.

    Returns
    -------
    charge : `np.ndarray` of shape (nFibers, nWavelengths)
        Trapped charge.
    """
    profile = model.spatialProfile.profile
    charge = np.zeros_like(profile, dtype=float)
    for start, duration, rate in history:
        perComponent = np.array(
            [comp.charge(np.array([time]), start, duration, 1.0)[0] for comp in model.components]
        )
        charge += rate[..., None] * profile * perComponent
    return charge


def makePfsArm(
    identity: Identity,
    fiberId: np.ndarray[tuple[int], np.dtype[np.integer]],
    flux: np.ndarray[tuple[int, int], np.dtype[np.floating]],
) -> PfsArm:
    """Construct a real PfsArm without running the upstream pipeline.

    Parameters
    ----------
    identity : `pfs.datamodel.identity.Identity`
        Identity.
    fiberId : `np.ndarray` of type `int`, shape (nFibers)
        Fiber ID.
    flux : `np.ndarray` of type `float`, shape (nFibers, nWavelengths)
        Flux.

    Returns
    -------
    pfsArm : `pfs.drp.stella.datamodel.drp.PfsArm`
        PfsArm object.
    """
    nFibers, nWavelengths = flux.shape
    covar = np.zeros((nFibers, 3, nWavelengths), dtype=np.float32)
    covar[:, 0, :] = 1.0
    return PfsArm(
        identity=identity,
        fiberId=fiberId.copy(),
        wavelength=np.tile(np.linspace(1000.0, 1001.0, nWavelengths), (nFibers, 1)),
        flux=np.array(flux, dtype=np.float32, copy=True),
        mask=np.zeros(flux.shape, dtype=np.int32),
        sky=np.zeros(flux.shape, dtype=np.float32),
        norm=np.ones(flux.shape, dtype=np.float32),
        covar=covar,
        flags=MaskHelper(),
        metadata={},
    )


class InferPersistence1DTestCase(lsst.utils.tests.TestCase):
    def testStepAgainstAnalytic(self):
        model = makeModel()
        profile = model.spatialProfile.profile
        sequence = makeSequence()
        for dtype in (np.float32, np.float64):
            with self.subTest(dtype=dtype.__name__):
                state = np.zeros(profile.shape, dtype=dtype)
                for i, (start, duration, rate) in enumerate(sequence):
                    with self.subTest(exposure=i):
                        end = start + duration
                        nextStart = sequence[i + 1][0] if i + 1 < len(sequence) else end
                        oldHistory = sequence[:i]
                        history = sequence[: i + 1]
                        expectedReleased = (
                            analyticCharge(model, oldHistory, start) - analyticCharge(model, oldHistory, end)
                        ).sum(axis=-1)

                        released = model.releasedCharge(state, duration)
                        qEnd, qNext = model.step(
                            state,
                            rate.astype(dtype),
                            duration,
                            dtGap=nextStart - end,
                            newShape=profile,
                        )
                        np.testing.assert_allclose(
                            qEnd,
                            analyticCharge(model, history, end),
                            rtol=2e-6,
                            atol=1e-7,
                        )
                        np.testing.assert_allclose(
                            qNext,
                            analyticCharge(model, history, nextStart),
                            rtol=2e-6,
                            atol=1e-7,
                        )
                        np.testing.assert_allclose(released, expectedReleased, rtol=2e-6, atol=1e-7)
                        state = qNext

    def testSyntheticVisits(self):
        model = makeModel()
        sequence = makeSequence()
        fiberId = model.spatialProfile.fiberId
        epoch = Time("2026-01-01T00:00:00", format="isot", scale="tai")
        arms = {}
        expected = {}
        for i, (start, duration, rate) in enumerate(sequence):
            visit = 100 + i
            # Only charges captured during earlier exposures count as persistence.
            persistence = (
                analyticCharge(model, sequence[:i], start)
                - analyticCharge(model, sequence[:i], start + duration)
            ).sum(axis=-1)
            identity = Identity(
                visit=visit,
                arm="n",
                spectrograph=1,
                pfsDesignId=0x12345678,
                obsTime=(epoch + TimeDelta(start + duration / 2, format="sec")).isot,
                expTime=duration,
            )
            arms[visit] = makePfsArm(identity, fiberId, rate * duration + persistence)
            expected[visit] = persistence

        # Mock only Butler I/O. runQuantum(), run() and all data objects are real.
        # Supply inputs and outputs in different orders to exercise visit matching.
        visits = list(arms)
        inputArmRefs = {v: SimpleNamespace(dataId={"visit": v}) for v in visits}
        outputPersistenceRefs = {v: SimpleNamespace(dataId={"visit": v}) for v in visits}
        modelRef = object()
        inputRefs = SimpleNamespace(
            pfsArm=[inputArmRefs[v] for v in reversed(visits)],
            h4Persistence1DBasicModel=modelRef,
        )
        outputRefs = SimpleNamespace(
            h4Persistence1D=[outputPersistenceRefs[v] for v in visits[1:] + visits[:1]],
        )
        butler = Mock()
        butler.get.side_effect = lambda ref: model if ref is modelRef else arms[ref.dataId["visit"]]

        task = InferPersistence1DTask()
        task.runQuantum(butler, inputRefs, outputRefs)

        self.assertEqual(butler.put.call_count, len(visits))
        for visit, call in zip(visits, butler.put.call_args_list):
            with self.subTest(visit=visit):
                result, ref = call.args
                self.assertIs(ref, outputPersistenceRefs[visit])
                self.assertIsInstance(result, H4Persistence1D)
                self.assertEqual(result.identity.getDict(), arms[visit].identity.getDict())
                np.testing.assert_array_equal(result.fiberId, fiberId)
                np.testing.assert_allclose(result.flux, expected[visit], rtol=2e-6, atol=1e-7)


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    runTests(globals())
