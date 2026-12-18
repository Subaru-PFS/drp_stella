import sys
import types
import unittest

import numpy as np

import lsst.utils.tests

from pfs.datamodel import Identity, MaskHelper
from pfs.drp.stella.combineSpectra import calculateInputFractions, combineSpectraSets
from pfs.drp.stella.datamodel import PfsArm
from pfs.drp.stella.mergeArms import MergeArmsTask


class NormCorrectionMetadataTestCase(lsst.utils.tests.TestCase):
    """Test that mergeArms records each arm's norm-correction header keywords"""
    def makeSpectra(self, arm, metadata):
        return types.SimpleNamespace(identity=types.SimpleNamespace(arm=arm), metadata=metadata)

    def testMetadata(self):
        task = MergeArmsTask()
        spectra = [
            self.makeSpectra(
                "b", {"PFS.NORMCORR.VERSION": 1, "PFS.NORMCORR.THETAPHI": "calib-b", "OTHER": 3}
            ),
            self.makeSpectra("r", {"PFS.NORMCORR.VERSION": 1, "PFS.NORMCORR.THETAPHI": "calib-r"}),
            self.makeSpectra("b", {"PFS.NORMCORR.VERSION": 1, "PFS.NORMCORR.THETAPHI": "calib-b"}),  # SM2
            self.makeSpectra("n", {}),  # version 0
        ]
        metadata = task.getNormCorrectionMetadata(spectra)
        self.assertEqual(metadata, {
            "PFS.NORMCORR.VERSION.B": 1, "PFS.NORMCORR.THETAPHI.B": "calib-b",
            "PFS.NORMCORR.VERSION.R": 1, "PFS.NORMCORR.THETAPHI.R": "calib-r",
        })

        spectra.append(self.makeSpectra("r", {"PFS.NORMCORR.VERSION": 1, "PFS.NORMCORR.THETAPHI": "other"}))
        with self.assertRaises(RuntimeError):
            task.getNormCorrectionMetadata(spectra)


class CombinationWeightsTestCase(lsst.utils.tests.TestCase):
    """Test each input's share of the combination (calculateInputFractions)"""
    def testWeights(self):
        rng = np.random.RandomState(12345)
        numFibers, length = 5, 50
        flags = MaskHelper(BAD=0, SAT=1, NO_DATA=2)
        variances = [rng.uniform(1, 2, size=(numFibers, length)), rng.uniform(1, 2, size=(numFibers, length))]
        spectra = []
        for arm, variance in zip("br", variances):
            flux = rng.uniform(size=(numFibers, length))
            covar = np.zeros((numFibers, 3, length))
            covar[:, 0] = variance
            spectra.append(PfsArm(
                Identity(visit=12345, arm=arm, spectrograph=1), np.arange(numFibers),
                np.tile(np.linspace(600, 700, length), (numFibers, 1)), flux,
                np.zeros_like(flux, dtype=np.int32), np.zeros_like(flux), np.ones_like(flux), covar,
                flags, {},
            ))
        spectra[1].mask[:, :10] = flags["BAD"]  # b alone
        spectra[0].mask[:, -10:] = flags["BAD"]  # r alone
        spectra[0].mask[:, -2:] |= flags["NO_DATA"]  # neither has good data:  both are used
        spectra[1].mask[:, -2:] = flags["NO_DATA"]

        combination = combineSpectraSets(spectra, flags, ["BAD", "NO_DATA"])
        wb, wr = calculateInputFractions(combination.weights)
        self.assertFloatsAlmostEqual(wb + wr, 1.0, atol=1e-12)
        self.assertFloatsEqual(wb[:, :10], 1.0)
        self.assertFloatsEqual(wr[:, -10:-2], 1.0)
        middle = slice(10, length - 10)
        expect = (1/variances[0])/(1/variances[0] + 1/variances[1])
        self.assertFloatsAlmostEqual(wb[:, middle], expect[:, middle], rtol=1e-12)
        self.assertFloatsAlmostEqual(wb[:, -2:], expect[:, -2:], rtol=1e-12)

        # The arm coordinate, as mergeArms computes it:  b is slot 0, r slot 1
        armCoord = wr
        self.assertFloatsAlmostEqual(armCoord[:, middle], 1 - expect[:, middle], rtol=1e-12)


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    setup_module(sys.modules["__main__"])
    unittest.main(failfast=True)
