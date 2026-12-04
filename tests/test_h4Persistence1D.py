"""FITS round-trip tests for the H4RG persistence datamodel."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import lsst.utils.tests
from pfs.drp.stella.tests.utils import runTests

from pfs.datamodel.identity import Identity
from pfs.datamodel.h4Persistence1D import (
    H4Persistence1D,
    H4Persistence1DBasicModel,
    SpatialProfile,
    TrapComponent,
)


class H4Persistence1DTestCase(lsst.utils.tests.TestCase):
    def testModelRoundTrip(self):
        components = [
            TrapComponent(fraction=0.01, tau=30.0, fMid=0.0, fractionErr=0.001),
            TrapComponent(fraction=0.02, tau=100.0, fMid=0.4, fractionErr=0.002),
            TrapComponent(fraction=0.03, tau=500.0, fMid=1.0, fractionErr=0.003),
        ]
        fiberId = np.array([11, 3], dtype=np.int32)
        # Test both a shared spatial profile and one profile per component.
        for shape in ((2, 7), (2, 7, len(components))):
            with self.subTest(shape=shape), TemporaryDirectory() as directory:
                profile = 0.5 + np.arange(np.prod(shape), dtype=float).reshape(shape) / 13
                model = H4Persistence1DBasicModel(
                    components=components,
                    spatialProfile=SpatialProfile(fiberId, profile),
                    name="synthetic-model",
                )
                path = str(Path(directory) / "model.fits")
                model.writeFits(path)
                restored = H4Persistence1DBasicModel.readFits(path)

                self.assertEqual(restored.name, model.name)
                self.assertEqual(restored.components, components)
                np.testing.assert_array_equal(restored.spatialProfile.fiberId, fiberId)
                # SPATIALPROF is stored in single precision.
                np.testing.assert_allclose(
                    restored.spatialProfile.profile,
                    model.spatialProfile.profile,
                    rtol=1e-7,
                    atol=0,
                )

    def testPersistenceRoundTrip(self):
        identity = Identity(
            visit=123,
            arm="n",
            spectrograph=1,
            pfsDesignId=0x12345678,
            obsTime="2026-01-01T00:00:15.000",
            expTime=30.0,
        )
        fiberId = np.array([11, 3], dtype=np.int32)
        flux = np.arange(14, dtype=np.float32).reshape(2, 7) / 3
        persistence = H4Persistence1D(fiberId=fiberId, flux=flux, identity=identity)
        with TemporaryDirectory() as directory:
            path = str(Path(directory) / "persistence.fits")
            persistence.writeFits(path)
            restored = H4Persistence1D.readFits(path)

        # Identity.__eq__ does not compare obsTime or expTime.
        self.assertEqual(restored.identity.getDict(), identity.getDict())
        np.testing.assert_array_equal(restored.fiberId, fiberId)
        np.testing.assert_array_equal(restored.flux, flux)
        self.assertEqual(restored.fiberId.dtype, np.dtype(np.int32))
        self.assertEqual(restored.flux.dtype, np.dtype(np.float32))

        # Selection must preserve the requested fiber order.
        selected = restored.select(fiberId[::-1])
        np.testing.assert_array_equal(selected.fiberId, fiberId[::-1])
        np.testing.assert_array_equal(selected.flux, flux[::-1])
        self.assertEqual(selected.identity.getDict(), identity.getDict())


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    runTests(globals())
