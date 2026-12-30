import os
import tempfile

import numpy as np

import lsst.utils.tests

import astropy.io.fits

from pfs.drp.stella.fitKernelSky import readFiberKernels
from pfs.drp.stella.focalPlaneFunction import (KernelOversampledSpline, PfsKernelOversampledSpline, kernelTap,
                                               lineThroughputFactor)
from pfs.drp.stella.tests import runTests


class ReadFiberKernelsTestCase(lsst.utils.tests.TestCase):
    """Kernels read by readFiberKernels sum to 1 at every wavelength"""

    def setUp(self):
        self.rng = np.random.RandomState(12345)
        self.numTaps = 13
        self.fiberId = np.array([3, 7, 11], dtype=np.int32)
        self.tt = np.linspace(-1.2, 1.2, 25)
        self.wavelength = np.linspace(600, 980, 25)

    def write(self, **arrays):
        handle, filename = tempfile.mkstemp(suffix=".npz")
        os.close(handle)
        self.addCleanup(os.remove, filename)
        np.savez(filename, fiberId=self.fiberId, **arrays)
        return filename

    def profile(self, rows):
        """Kernels near a delta function, ``rows`` rows each, with sums that are not 1"""
        kernel = 0.02*self.rng.uniform(size=(len(self.fiberId), rows, self.numTaps))
        kernel[:, :, self.numTaps//2] += 1.0
        return kernel

    def assertUnitSum(self, kernels, segments=0):
        self.assertEqual(set(kernels.keys()), set(self.fiberId.tolist()))
        for kernel in kernels.values():
            total = sum(kernelTap(kernel, nn, self.tt, segments, self.wavelength)
                        for nn in range(self.numTaps))
            self.assertFloatsAlmostEqual(np.asarray(total), 1.0, atol=1.0e-12)

    def testPolynomial(self):
        """The wavelength terms are made to sum to zero"""
        kernel = self.profile(2)
        kernel[:, 1] -= 0.01   # a colour term:  the slope sums to -0.13
        kernels = readFiberKernels(self.write(kernel_202611=kernel))
        self.assertUnitSum(kernels)
        # the shape is kept:  only a multiple of the constant part is removed from the slope
        for ii, fiberId in enumerate(self.fiberId):
            constant = kernel[ii, 0]/kernel[ii, 0].sum()
            slope = kernel[ii, 1]/kernel[ii, 0].sum()
            self.assertFloatsAlmostEqual(kernels[fiberId][1], slope - slope.sum()*constant, atol=1.0e-14)

    def testNodes(self):
        """Kernels at wavelength nodes are normalised node by node"""
        nodes = np.array([650.0, 720.0, 780.0, 830.0, 880.0, 940.0])
        kernels = readFiberKernels(self.write(kernel_202611=self.profile(len(nodes)), segments=len(nodes),
                                              segmentNodes=nodes))
        self.assertUnitSum(kernels, dict(nodes=nodes))

    def testLineThroughput(self):
        """Line-throughput coefficients are read with the kernels; unmeasured fibers have none"""
        coeffs = np.array([[0.01, -0.02, 0.0, 0.005], [np.nan]*4, [0.0, 0.01, 0.0, 0.0]])
        kernels = readFiberKernels(self.write(kernel_202611=self.profile(2), lineThroughput=coeffs,
                                              lineThroughputWindow=31, lineThroughputPercentile=25.0))
        self.assertEqual(set(kernels.lineThroughput), {3, 11})
        self.assertFloatsEqual(kernels.lineThroughput[3], coeffs[0])
        self.assertEqual(kernels.lineThroughputWindow, 31)
        self.assertEqual(kernels.lineThroughputPercentile, 25.0)
        self.assertEqual(readFiberKernels(self.write(kernel_202611=self.profile(2))).lineThroughput, {})


class LineThroughputTestCase(lsst.utils.tests.TestCase):
    """The line-throughput factor, and KernelOversampledSpline with it"""

    def setUp(self):
        self.numPixels = 400
        self.wavelength = np.linspace(700.0, 900.0, self.numPixels)
        self.continuum = 100.0 + 0.1*np.arange(self.numPixels)
        lines = np.zeros(self.numPixels)
        for center in (60, 150, 260, 330):
            lines += 1000.0*np.exp(-0.5*((np.arange(self.numPixels) - center)/1.5)**2)
        self.lines = lines

    def testFactor(self):
        """The factor scales the lines, not the continuum"""
        coeffs = np.array([0.02, 0.01])
        factor = lineThroughputFactor(self.continuum + self.lines, self.wavelength, coeffs)
        tt = np.polynomial.legendre.legval((self.wavelength - 800.0)/170.0, coeffs)
        peak = self.lines > 500
        expected = 1 + tt*self.lines/(self.continuum + self.lines)
        self.assertFloatsAlmostEqual(factor[peak], expected[peak], rtol=2e-3)
        # the continuum (a running low percentile) sits a little below a sloping one
        far = self.lines < 1e-6
        self.assertFloatsAlmostEqual(factor[far], 1.0, atol=1e-3)
        # no correction for unmeasured fibers, or a model without lines
        self.assertFloatsEqual(lineThroughputFactor(self.continuum + self.lines, self.wavelength,
                                                    np.array([np.nan, 0.0])), 1.0)
        self.assertFloatsAlmostEqual(lineThroughputFactor(self.continuum, self.wavelength, coeffs), 1.0,
                                     atol=1e-3)

    def makeSpline(self, lineThroughput):
        """A spline through the sky, with three fibers' kernels at wavelength nodes"""
        from scipy.interpolate import make_lsq_spline
        inner = np.linspace(self.wavelength[0], self.wavelength[-1], 300)
        knots = np.concatenate(([inner[0]]*3, inner, [inner[-1]]*3))
        coeffs = make_lsq_spline(self.wavelength, self.continuum + self.lines, knots, 3).c
        fiberId = np.array([3, 7, 11])
        nodes = np.array([720.0, 800.0, 880.0])
        kernels = np.zeros((3, len(nodes), 13))
        kernels[:, :, 5:8] = [0.2, 0.6, 0.2]
        return KernelOversampledSpline(knots, coeffs, 3, fiberId, kernels, np.zeros(3), np.full(3, np.inf),
                                       np.nan, 0.0, None, dict(nodes=nodes), lineThroughput)

    def testEvaluate(self):
        """The model is the kernel model times the factor, and survives writing and reading"""
        lineThroughput = np.array([[0.03, 0.0, 0.0, 0.0], [np.nan]*4, [0.0, -0.02, 0.01, 0.0]])
        plain = self.makeSpline(None)
        scaled = self.makeSpline(lineThroughput)
        fiberId = np.array([3, 7, 11, 99])
        wavelengths = np.repeat(self.wavelength[None, :], len(fiberId), axis=0)
        positions = np.zeros((len(fiberId), 2))
        before = plain.evaluate(wavelengths, fiberId, positions, withVariance=False)
        after = scaled.evaluate(wavelengths, fiberId, positions, withVariance=False)
        good = ~before.masks
        for ii, ff in enumerate(fiberId):
            cc = (lineThroughput[[3, 7, 11].index(ff)] if ff in (3, 7, 11) else np.array([np.nan]))
            factor = lineThroughputFactor(before.values[ii], self.wavelength, cc, good=good[ii])
            self.assertFloatsAlmostEqual(after.values[ii][good[ii]], (before.values[ii]*factor)[good[ii]],
                                         rtol=1e-12)
        self.assertGreater(np.max(np.abs(after.values[0] - before.values[0])[good[0]]), 1.0)
        self.assertFloatsEqual(after.values[1], before.values[1])
        # the rows give the same model
        rows = scaled.designRows(self.wavelength, 11)
        self.assertFloatsAlmostEqual((rows @ scaled.coeffs)[good[2]], after.values[2][good[2]], rtol=1e-10)
        # FITS:  the line throughput and the kernels' nodes are kept
        fits = astropy.io.fits.HDUList([astropy.io.fits.PrimaryHDU()] + list(scaled.asDatamodel().toFits()))
        copy = KernelOversampledSpline(datamodel=PfsKernelOversampledSpline.fromFits(fits))
        np.testing.assert_array_equal(copy.lineThroughput, scaled.lineThroughput)
        self.assertFloatsEqual(copy.segments["nodes"], scaled.segments["nodes"])
        again = copy.evaluate(wavelengths, fiberId, positions, withVariance=False)
        self.assertFloatsEqual(again.values, after.values)


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    runTests(globals())
