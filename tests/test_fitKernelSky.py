import os
import tempfile

import numpy as np

import lsst.utils.tests

from pfs.drp.stella.fitKernelSky import readFiberKernels
from pfs.drp.stella.focalPlaneFunction import kernelTap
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


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    runTests(globals())
