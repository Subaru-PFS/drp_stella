import numpy as np

import lsst.utils.tests

from pfs.drp.stella.tests.utils import runTests
from pfs.drp.stella.utils.math import calculateSoftening

display = None


class CalculateSofteningTestCase(lsst.utils.tests.TestCase):
    def setUp(self):
        self.rng = np.random.RandomState(12345)

    def testRecoverSystematic(self):
        """Recover a systematic error added to the measurement errors"""
        num = 100000
        errors = self.rng.uniform(0.01, 0.1, num)
        systematic = 0.05
        residuals = self.rng.normal(0.0, np.hypot(errors, systematic))
        soften = calculateSoftening(residuals, errors)
        self.assertFloatsAlmostEqual(soften, systematic, rtol=0.03)
        chi2 = np.sum(residuals**2 / (errors**2 + soften**2))
        self.assertFloatsAlmostEqual(chi2 / num, 1.0, rtol=1.0e-6)

    def testDof(self):
        """Fewer degrees of freedom requires more softening"""
        errors = np.full(10, 0.1)
        residuals = self.rng.normal(0.0, 0.3, 10)
        soften = calculateSoftening(residuals, errors, dof=5)
        self.assertFloatsAlmostEqual(np.sum(residuals**2 / (errors**2 + soften**2)), 5.0, rtol=1.0e-6)
        self.assertGreater(soften, calculateSoftening(residuals, errors))

    def testNoSoftening(self):
        """Errors that are already large enough need no softening"""
        errors = np.ones(100)
        residuals = self.rng.normal(0.0, 0.1, 100)
        self.assertEqual(calculateSoftening(residuals, errors), 0.0)

    def testMaxSoften(self):
        """Softening beyond the maximum gives NaN"""
        errors = np.full(100, 0.01)
        residuals = self.rng.normal(0.0, 1.0, 100)
        self.assertTrue(np.isnan(calculateSoftening(residuals, errors, maxSoften=0.1)))
        self.assertTrue(np.isfinite(calculateSoftening(residuals, errors)))

    def testDegenerate(self):
        """No residuals or no degrees of freedom gives NaN"""
        self.assertTrue(np.isnan(calculateSoftening([], [])))
        self.assertTrue(np.isnan(calculateSoftening([1.0, 2.0], [0.1, 0.1], dof=0)))


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    runTests(globals())
