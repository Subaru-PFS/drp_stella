from typing import Optional

import numpy as np

import lsst.utils.tests
from lsst.pipe.base import Struct

from pfs.drp.stella.math import solveLeastSquaresDesign, solveNormalEquations, NormalEquationsAccumulator
from pfs.drp.stella.tests.utils import runTests, methodParametersProduct

display = None


class SolveLeastSquaresTestCase(lsst.utils.tests.TestCase):
    def setUp(self):
        self.rng = np.random.RandomState(12345)

    def doFit(
        self, num: int, noise: float, *, coeffs: Optional[np.ndarray] = None, debug: bool = False, **kwargs
    ) -> Struct:
        """Perform a least-squares fit

        We fit a quadratic function by calculating the design matrix and
        calling solveLeastSquaresDesign.

        Parameters
        ----------
        num : `int`
            Number of points.
        noise : `float`
            Noise level.
        coeffs : `numpy.ndarray`, optional
            Coefficients of the quadratic function.
        debug : `bool`, optional
            Display debugging information?
        **kwargs
            Additional arguments for `solveLeastSquaresDesign`.

        Returns
        -------
        x : `numpy.ndarray`
            Independent variable.
        y : `numpy.ndarray`
            Dependent variable.
        params : `numpy.ndarray`
            Fitted parameters.
        fit : `numpy.ndarray`
            Fitted values.
        resid : `numpy.ndarray`
            Residuals.
        """
        if coeffs is None:
            coeffs = np.array([1.0, 2.0, 3.0])

        xx = np.linspace(0, 10.0, num, dtype=float)
        design = np.vstack([xx**2, xx, np.ones_like(xx)]).T.copy()
        yy = np.dot(design, coeffs)

        meas = yy + self.rng.normal(0, noise, size=xx.shape)
        err = np.full_like(meas, noise)

        params = solveLeastSquaresDesign(design, meas, err, **kwargs)
        fit = np.dot(design, params)
        resid = meas - fit

        if debug:
            import matplotlib.pyplot as plt

            plt.plot(xx, meas, "ko")
            plt.plot(xx, yy, "k-")
            plt.plot(xx, fit, "b-")
            plt.show()

        return Struct(x=xx, y=yy, coeffs=coeffs, params=params, fit=fit, resid=resid)

    @methodParametersProduct(num=(10, 100, 1000), noise=(1.0e-1, 1.0e-2, 1.0e-3))
    def testBasic(self, num: int, noise: float):
        """Test basic operation

        We check that the fitting results are as expected.

        Parameters
        ----------
        num : `int`
            Number of points.
        noise : `float`
            Noise level.
        """
        results = self.doFit(num, noise)
        self.assertFloatsAlmostEqual(results.fit, results.y, atol=3 * noise)
        self.assertFloatsAlmostEqual(np.average(results.resid), 0.0, atol=1.0e-1)
        self.assertLess(np.std(results.resid), 1.2 * noise)

    def testForced(self, num=100, noise=1.0e-1):
        """Test forcing a parameter

        We check that the forced parameter is as expected.

        Parameters
        ----------
        num : `int`
            Number of points.
        noise : `float`
            Noise level.
        """
        # Check that we get the crazy parameter out if we force it
        value = 3.21
        results = self.doFit(
            num, noise, forced=np.array([True, False, False]), params=np.array([value, np.nan, np.nan])
        )
        self.assertEqual(results.params[0], value)

        # Check that we get good fit results if we give it a good parameter
        coeffs = np.array([value, 2.0, 3.0])
        results = self.doFit(
            num,
            noise,
            coeffs=coeffs,
            forced=np.array([True, False, False]),
            params=np.array([value, np.nan, np.nan]),
        )
        self.assertEqual(results.params[0], value)
        self.assertFloatsAlmostEqual(results.params[1:], coeffs[1:], atol=2.0e-2)
        self.assertFloatsAlmostEqual(results.fit, results.y, atol=3 * noise)
        self.assertFloatsAlmostEqual(np.average(results.resid), 0.0, atol=1.0e-1)
        self.assertLess(np.std(results.resid), 1.2 * noise)

    def testForcedMultiple(self, num=100, noise=1.0e-1):
        """Test forcing multiple parameters

        A miscount of the number of forced parameters used to leave a column
        of the reduced design matrix uninitialized when more than one
        parameter was forced.

        Parameters
        ----------
        num : `int`
            Number of points.
        noise : `float`
            Noise level.
        """
        coeffs = np.array([1.23, 4.56, 3.0])
        for _ in range(10):
            # The miscount left part of the reduced design matrix uninitialized, which only caused trouble
            # if the memory contained garbage, so dirty the heap first.
            junk = [np.full(num*size, np.nan) for size in (2, 3, 4)]
            del junk
            results = self.doFit(
                num,
                noise,
                coeffs=coeffs,
                forced=np.array([True, True, False]),
                params=np.array([coeffs[0], coeffs[1], np.nan]),
            )
            self.assertFloatsEqual(results.params[:2], coeffs[:2])
            self.assertFloatsAlmostEqual(results.params[2], coeffs[2], atol=5.0e-2)
            self.assertFloatsAlmostEqual(results.fit, results.y, atol=3 * noise)


class NormalEquationsTestCase(lsst.utils.tests.TestCase):
    """Tests of NormalEquationsAccumulator and solveNormalEquations

    These should give the same results as solveLeastSquaresDesign.
    """

    def setUp(self):
        self.rng = np.random.RandomState(12345)
        self.num = 1000
        self.numParams = 6
        self.design = self.rng.normal(size=(self.num, self.numParams))
        self.coeffs = self.rng.normal(size=self.numParams)
        self.err = self.rng.uniform(0.5, 2.0, size=self.num)
        self.meas = self.design @ self.coeffs + self.rng.normal(size=self.num) * self.err

    def accumulate(self, blockSize: int) -> NormalEquationsAccumulator:
        """Accumulate the normal equations for our data"""
        accumulator = NormalEquationsAccumulator(self.numParams, blockSize)
        for terms, meas, err in zip(self.design, self.meas, self.err):
            accumulator.add(terms, meas, err)
        self.assertEqual(accumulator.getNumParameters(), self.numParams)
        self.assertEqual(accumulator.getNumMeasurements(), self.num)
        return accumulator

    @methodParametersProduct(blockSize=(1, 7, 1000, 4096))
    def testAccumulator(self, blockSize: int):
        """Test that the accumulator matches solveLeastSquaresDesign

        Block sizes cover a single row, a partial final block, exactly one
        block and a block larger than the number of measurements.
        """
        expect = solveLeastSquaresDesign(self.design, self.meas, self.err)
        self.assertFloatsAlmostEqual(expect, self.coeffs, atol=0.2)  # Sanity check of the test data
        solution = self.accumulate(blockSize).solve()
        self.assertFloatsAlmostEqual(solution, expect, rtol=1.0e-12, atol=1.0e-12)

    def testForced(self):
        """Test forced parameters"""
        forced = np.zeros(self.numParams, dtype=bool)
        forced[[1, 4]] = True
        params = np.full(self.numParams, np.nan)  # NaN for free parameters shouldn't matter
        params[forced] = [1.23, -4.56]
        expect = solveLeastSquaresDesign(self.design, self.meas, self.err, forced=forced, params=params)
        solution = self.accumulate(100).solve(forced=forced, params=params)
        self.assertFloatsEqual(solution[forced], params[forced])
        self.assertFloatsAlmostEqual(solution, expect, rtol=1.0e-12, atol=1.0e-12)

        # Forcing all parameters
        forced[:] = True
        params = self.rng.normal(size=self.numParams)
        solution = self.accumulate(100).solve(forced=forced, params=params)
        self.assertFloatsEqual(solution, params)

        # Forcing without params forces to zero
        forced[:] = False
        forced[0] = True
        solution = self.accumulate(100).solve(forced=forced)
        self.assertEqual(solution[0], 0.0)

    def testInfiniteErrors(self):
        """Test that measurements with infinite errors are ignored"""
        expect = self.accumulate(100).solve()
        accumulator = self.accumulate(100)
        for terms in self.rng.normal(size=(10, self.numParams)):
            accumulator.add(terms, 1.0e6, np.inf)
        self.assertFloatsAlmostEqual(accumulator.solve(), expect, rtol=1.0e-12, atol=1.0e-12)

    def testEmpty(self):
        """Test that no measurements gives zeros"""
        accumulator = NormalEquationsAccumulator(self.numParams)
        self.assertFloatsEqual(accumulator.solve(), 0.0)

    def testSolveNormalEquations(self):
        """Test solveNormalEquations directly"""
        normalized = self.design / self.err[:, np.newaxis]
        fisher = normalized.T @ normalized
        rhs = normalized.T @ (self.meas / self.err)
        expect = solveLeastSquaresDesign(self.design, self.meas, self.err)
        self.assertFloatsAlmostEqual(solveNormalEquations(fisher, rhs), expect, rtol=1.0e-12, atol=1.0e-12)


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    runTests(globals())
