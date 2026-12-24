import os
import sys
import unittest
import pickle

import numpy as np

import lsst.utils.tests
import lsst.pex.exceptions
import lsst.daf.base
import lsst.geom
import lsst.afw.image
import lsst.afw.image.testUtils

from pfs.datamodel import CalibIdentity
import pfs.drp.stella as drpStella
from pfs.drp.stella.synthetic import makeSpectrumImage, SyntheticConfig, makeSyntheticDetectorMap
from pfs.drp.stella.buildFiberProfiles import BuildFiberProfilesTask

display = None


class FiberTraceSetTestCase(lsst.utils.tests.TestCase):
    def setUp(self):
        """Set parameters for artificial objects"""
        self.width = 11  # Width of trace
        self.height = 111  # Height of trace
        self.xy0 = lsst.geom.Point2I(123, 123)  # Origin for trace
        self.bbox = lsst.geom.Box2I(
            self.xy0, lsst.geom.Extent2I(self.width, self.height)
        )  # Bounding box for trace
        self.identity = CalibIdentity("2020-01-01", 5, "x", 12345)
        self.metadata = lsst.daf.base.PropertyList()
        self.metadata.add("METADATA", 12345)

    def assertMetadata(self, traces):
        """Assert that the metadata element of the FiberTraceSet is correct

        It's compared with the ``self.metadata``.
        """
        self.assertTrue(traces.getMetadata() is not None)
        self.assertTrue(traces.metadata is not None)
        self.assertListEqual(sorted(traces.metadata.names()), sorted(self.metadata.names()))
        for name in self.metadata.names():
            self.assertEqual(traces.metadata.get(name), self.metadata.get(name))

    def makeFiberTrace(self, fiberId):
        """Build a ``FiberTrace``

        Parameters
        ----------
        fiberId : `int`
            Fiber identifier for the trace.

        Returns
        -------
        trace : `pfs.drp.stella.FiberTrace`
            Artificial trace of a fiber.
        """
        trace = lsst.afw.image.MaskedImageF(self.width, self.height)
        trace.setXY0(self.xy0)
        rng = np.random.RandomState(12345)
        trace.image.array[:] = rng.uniform(size=trace.image.array.shape)
        trace.mask.addMaskPlane(drpStella.fiberMaskPlane)
        maskVal = trace.mask.getPlaneBitMask(drpStella.fiberMaskPlane)
        trace.mask.array[:] = maskVal
        return drpStella.FiberTrace(trace, fiberId)

    def makeFiberTraceSet(self, num):
        """Build a ``FiberTraceSet``

        Parameters
        ----------
        num : int
            Number of component ``FiberTrace``s.

        Returns
        -------
        traces : `pfs.drp.stella.FiberTraceSet`
            Set of fiber traces.
        """
        traces = drpStella.FiberTraceSet(123, self.metadata)
        for ii in range(num):
            traces.add(self.makeFiberTrace(ii))
        self.assertEqual(len(traces), num)
        return traces

    def assertFiberTraceSet(self, traces, num):
        """Assert that the ``FiberTraceSet`` is as expected

        We check the number of elements, that they're in the expected order,
        and that the metadata is as expected.

        Parameters
        ----------
        traces : `pfs.drp.stella.FiberTraceSet`
            Set of fiber traces.
        num : `int`
            Number of component fiber traces to expect.
        """
        self.assertEqual(len(traces), num)
        for ii, tt in enumerate(traces):
            self.assertEqual(tt.fiberId, ii)
        self.assertMetadata(traces)

    def testBasics(self):
        """Test construction, getters, setters, iteration"""
        traces = drpStella.FiberTraceSet(123, self.metadata)
        # Have reserved space, but empty
        self.assertEqual(len(traces), 0)
        self.assertEqual(traces.size(), 0)
        self.assertMetadata(traces)

        # Populate
        num = 5
        for ii in range(num):
            traces.add(self.makeFiberTrace(ii))
            self.assertEqual(len(traces), ii + 1)
            self.assertEqual(traces.size(), ii + 1)
        self.assertEqual(len(traces), num)
        for ii in range(num):
            self.assertEqual(traces.get(ii).fiberId, ii)
            self.assertEqual(traces[ii].fiberId, ii)
        self.assertEqual(len(traces), num)
        # Iteration
        for ii, tt in enumerate(traces):
            self.assertEqual(tt.fiberId, ii)

        # Can't get with index out of limits
        with self.assertRaises(IndexError):
            traces.get(num)
        with self.assertRaises(IndexError):
            traces[num]
        with self.assertRaises(IndexError):
            traces.get(-1)
        with self.assertRaises(IndexError):
            traces[-1]

        # Set different values
        for ii, jj in zip(range(num), reversed(range(num))):
            traces.set(ii, self.makeFiberTrace(jj))
            self.assertEqual(traces.get(ii).fiberId, jj)
            traces.set(ii, self.makeFiberTrace(ii))
            self.assertEqual(traces[ii].fiberId, ii)
        self.assertEqual(len(traces), num)

        # Can't set with index out of limits
        with self.assertRaises(IndexError):
            traces.set(num, self.makeFiberTrace(num))
        with self.assertRaises(IndexError):
            traces[num] = self.makeFiberTrace(num)
        with self.assertRaises(IndexError):
            traces.set(-1, self.makeFiberTrace(num))
        with self.assertRaises(IndexError):
            traces[-1] = self.makeFiberTrace(num)

        self.assertEqual(len(traces), num)

    def testPickle(self):
        """Test that a ``FiberTraceSet`` can be pickled"""
        num = 5
        traces = self.makeFiberTraceSet(num)
        copy = pickle.loads(pickle.dumps(traces))
        self.assertFiberTraceSet(copy, num)

    def testApplyMask(self):
        """Test application of trace mask to image"""
        traces = drpStella.FiberTraceSet(123, self.metadata)
        num = 5
        space = 10  # Space between traces
        fullWidth = num*self.width + (num - 1)*space
        fullHeight = self.height + self.xy0.getY()
        expect = lsst.afw.image.Mask(fullWidth, fullHeight)
        expect.set(0)
        for ii in range(num):
            ft = self.makeFiberTrace(ii)
            x0 = ii*(self.width + space)
            y0 = ft.trace.getY0()
            ft.trace.setXY0(lsst.geom.Point2I(x0, y0))
            traces.add(ft)
            subExpect = expect[ft.trace.getBBox(), lsst.afw.image.PARENT]
            subExpect.set(ft.trace.mask.getPlaneBitMask(drpStella.fiberMaskPlane))
        self.assertEqual(len(traces), num)

        mask = lsst.afw.image.Mask(fullWidth, fullHeight)
        traces.applyToMask(mask)
        self.assertImagesEqual(mask, expect)

    def testDatamodel(self):
        """Test conversion to `pfs.datamodel.PfsFiberTrace`"""
        num = 5
        traces = self.makeFiberTraceSet(num)

        calibDate = "2018-08-20"
        spectrograph = 3
        arm = "r"
        visit0 = 12345
        dataId = dict(calibDate=calibDate, spectrograph=spectrograph, arm=arm, visit0=visit0)

        converted = drpStella.FiberTraceSet.fromPfsFiberTrace(traces.toPfsFiberTrace(dataId))

        self.metadata.add("ARM", arm)
        self.metadata.add("SPECTROGRAPH", spectrograph)
        self.assertFiberTraceSet(converted, num)

    def testReadWriteFits(self):
        """Test reading and writing to/from FITS"""
        num = 5
        traces = self.makeFiberTraceSet(num)

        dirName = os.path.splitext(__file__)[0]
        if not os.path.exists(dirName):
            os.makedirs(dirName)
        filename = os.path.join(dirName, "pfsFiberTrace-2018-08-20-123456-r3.fits")

        if os.path.exists(filename):
            os.unlink(filename)

        try:
            traces.writeFits(filename)
            copy = drpStella.FiberTraceSet.readFits(filename)
            self.assertFiberTraceSet(copy, num)
        except Exception:
            raise  # Leave file for manual inspection
        else:
            os.unlink(filename)

    def testExtractSpectra(self):
        """Test that simultaneous extraction of many spectra works"""
        config = SyntheticConfig()
        config.height = 256
        config.width = 128
        config.separation = 6.54321
        config.fwhm = 3.21
        config.slope = 0.0

        flux = 1.0e5
        rtol = 2.0e-3

        evenFlat = makeSpectrumImage(flux, config.dims, config.traceCenters[0::2],
                                     config.traceOffset, config.fwhm)
        oddFlat = makeSpectrumImage(flux, config.dims, config.traceCenters[1::2],
                                    config.traceOffset, config.fwhm)
        allFlat = makeSpectrumImage(flux, config.dims, config.traceCenters, config.traceOffset, config.fwhm)
        detMap = makeSyntheticDetectorMap(config)

        mask = lsst.afw.image.Mask(allFlat.getBBox())
        mask.set(0)
        variance = lsst.afw.image.ImageF(allFlat.getBBox())
        variance.set(10000.0)

        evenExposure = lsst.afw.image.makeExposure(lsst.afw.image.makeMaskedImage(evenFlat, mask, variance))
        oddExposure = lsst.afw.image.makeExposure(lsst.afw.image.makeMaskedImage(oddFlat, mask, variance))

        task = BuildFiberProfilesTask()
        task.config.pruneMinLength = 200
        task.config.findThreshold = 10
        task.config.profileOversample = 25
        evenProfiles = task.run(evenExposure, self.identity, detectorMap=detMap).profiles
        oddProfiles = task.run(oddExposure, self.identity, detectorMap=detMap).profiles
        evenTraces = evenProfiles.makeFiberTracesFromDetectorMap(detMap)
        oddTraces = oddProfiles.makeFiberTracesFromDetectorMap(detMap)

        self.assertEqual(len(evenTraces), len(config.traceCenters[0::2]))
        self.assertEqual(len(oddTraces), len(config.traceCenters[1::2]))

        allTraces = drpStella.FiberTraceSet.fromCombination(evenTraces, oddTraces)
        self.assertEqual(len(allTraces), config.numFibers)
        for ft in allTraces:
            ft.trace.image.array /= ft.trace.image.array.sum(axis=1)[:, np.newaxis]

        # Vanilla extraction
        spectra = allTraces.extractSpectra(lsst.afw.image.makeMaskedImage(allFlat, mask, variance))
        self.assertEqual(len(spectra), config.numFibers)
        for ii, ss in enumerate(spectra):
            self.assertFloatsAlmostEqual(ss.flux, flux, rtol=rtol)
            self.assertFloatsEqual(ss.mask.array, 0)
            self.assertTrue(np.all(ss.variance > 0))
            self.assertTrue(np.all(np.isfinite(ss.variance)))

        # Ditto, with a row entirely bad
        # Flux should be zero in the bad row, and it should be masked NO_DATA|BAD
        bad = mask.getPlaneBitMask("BAD")
        noData = mask.getPlaneBitMask("NO_DATA")
        badRow = 123
        isGood = np.arange(config.height) != badRow
        mask.array[badRow, :] |= bad
        spectra = allTraces.extractSpectra(lsst.afw.image.makeMaskedImage(allFlat, mask, variance), bad, 0.0)
        self.assertEqual(len(spectra), config.numFibers)
        for ii, ss in enumerate(spectra):
            self.assertFloatsAlmostEqual(ss.flux, np.where(np.arange(config.height) == badRow, 0.0, flux),
                                         rtol=rtol)
            self.assertFloatsEqual(ss.mask.array[0],
                                   np.where(np.arange(config.height) == badRow, noData | bad, 0))
            self.assertTrue(np.all(ss.variance[isGood] > 0))

        # Bad column on every trace
        # Flux should still be reasonable, the masked pixels will be ignored
        # and the mask will show no sign of the bad pixels.
        mask.array[:] = 0
        for col in config.traceCenters:
            mask.array[:, int(col)] = bad
            allFlat.array[:, int(col)] = np.nan

        spectra = allTraces.extractSpectra(lsst.afw.image.makeMaskedImage(allFlat, mask, variance), bad, 0.0)
        self.assertEqual(len(spectra), config.numFibers)
        for ii, ss in enumerate(spectra):
            self.assertFloatsAlmostEqual(ss.flux, flux, rtol=2*rtol)
            self.assertFloatsEqual(ss.mask.array[0], 0)
            self.assertTrue(np.all(ss.variance > 0))
            self.assertTrue(np.all(np.isfinite(ss.variance)))

    def testExtractionVariance(self):
        """Test that the extracted variance matches the scatter in the flux

        The flux is measured without weighting by the inverse variance. When
        the variance varies over the trace (e.g., a bright source dominated by
        Poisson noise), the variance of that estimator is larger than the
        inverse of the inverse-variance weighted matrix diagonal.
        """
        rng = np.random.default_rng(12345)
        width, height = 64, 1000
        sigma = 1.3
        radius = 5
        flux = 1.0e5  # bright, so the variance varies strongly over the trace
        readNoise = 4.0
        numRealizations = 50
        centers = [15.3, 31.6, 47.1]
        dims = lsst.geom.Extent2I(width, height)

        traces = drpStella.FiberTraceSet(len(centers))
        for ii, cc in enumerate(centers):
            profile = drpStella.FiberProfile.makeGaussian(sigma, height, radius, 10)
            traces.add(profile.makeFiberTrace(dims, lambda rows, cc=cc: np.full_like(rows, cc), ii + 1))

        spectra = drpStella.SpectrumSet(len(traces), height)
        for ss, tt in zip(spectra, traces):
            ss.fiberId = tt.fiberId
            ss.flux[:] = flux
            ss.mask.array[:] = 0
            ss.variance[:] = 0.0
            ss.norm[:] = 1.0
        bbox = lsst.geom.Box2I(lsst.geom.Point2I(0, 0), dims)
        model = spectra.makeImage(bbox, traces).array.astype(float)
        variance = model + readNoise**2

        fluxes = []
        variances = []
        for _ in range(numRealizations):
            image = lsst.afw.image.MaskedImageF(bbox)
            image.image.array[:] = model + rng.normal(size=model.shape)*np.sqrt(variance)
            image.variance.array[:] = variance
            image.mask.array[:] = 0
            extracted = traces.extractSpectra(image, 0)
            fluxes.append([ss.flux for ss in extracted])
            variances.append([ss.variance for ss in extracted])
        fluxes = np.array(fluxes)
        variances = np.array(variances)

        empirical = np.var(fluxes, axis=0, ddof=1).mean()
        reported = variances.mean()
        # Expect agreement to within the statistical uncertainty: ~sqrt(2/(numRealizations*height*3)) < 1%
        self.assertFloatsAlmostEqual(empirical/reported, 1.0, atol=0.03)

    def testExtractSubimage(self):
        """Test extraction from an image with a non-zero xy0

        The results for the rows and fibers covered by the sub-image should
        match extraction from the full image. The traces overlap, and vary from
        row to row, so this checks that the correct rows of the traces are used
        for the normalization and the overlaps, and that overlaps extending
        beyond the edge of the image are handled.
        """
        width, height = 64, 300
        sigma = 1.3
        radius = 5
        flux = 1.0e4
        centers = [10.2, 16.7, 23.1, 29.6, 36.0, 42.4, 48.9]  # Overlapping
        dims = lsst.geom.Extent2I(width, height)

        traces = drpStella.FiberTraceSet(len(centers))
        rows = np.arange(height)
        for ii, cc in enumerate(centers):
            profile = drpStella.FiberProfile.makeGaussian(sigma, height, radius, 10)
            trace = profile.makeFiberTrace(dims, lambda rr, cc=cc: np.full_like(rr, cc), ii + 1)
            trace.trace.image.array *= (1.0 + rows/height + 0.1*ii)[:, np.newaxis]  # Vary from row to row
            traces.add(trace)

        spectra = drpStella.SpectrumSet(len(traces), height)
        for ss, tt in zip(spectra, traces):
            ss.fiberId = tt.fiberId
            ss.flux[:] = flux
            ss.mask.array[:] = 0
            ss.variance[:] = 0.0
            ss.norm[:] = 1.0
        bbox = lsst.geom.Box2I(lsst.geom.Point2I(0, 0), dims)
        image = lsst.afw.image.MaskedImageF(bbox)
        image.image.array[:] = spectra.makeImage(bbox, traces).array
        image.variance.array[:] = 100.0
        image.mask.array[:] = 0

        full = traces.extractSpectra(image, 0)

        # The sub-image cuts through the overlapping traces of the last few fibers
        yStart, yStop = 100, 200
        xStart, xStop = 3, 45
        subBox = lsst.geom.Box2I(lsst.geom.Point2I(xStart, yStart), lsst.geom.Point2I(xStop - 1, yStop - 1))
        sub = traces.extractSpectra(image.Factory(image, subBox, lsst.afw.image.PARENT), 0)

        for ff, ss in zip(full, sub):
            self.assertEqual(len(ss), yStop - yStart)
            self.assertTrue(np.all(np.isfinite(ss.flux)))
            self.assertTrue(np.all(np.isfinite(ss.variance)))
        for ii in (1, 2, 3, 4):  # Fibers whose traces and neighbors' overlaps are entirely in the sub-image
            self.assertFloatsAlmostEqual(sub[ii].norm, full[ii].norm[yStart:yStop], rtol=1.0e-6)
            self.assertFloatsAlmostEqual(sub[ii].flux, full[ii].flux[yStart:yStop], rtol=1.0e-5)
            # makeImage uses the same trace normalization as extraction, so we recover the input flux
            self.assertFloatsAlmostEqual(sub[ii].flux, flux, rtol=1.0e-4)


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    setup_module(sys.modules["__main__"])
    from argparse import ArgumentParser
    parser = ArgumentParser(__file__)
    parser.add_argument("--display", help="Display backend")
    args, argv = parser.parse_known_args()
    display = args.display
    unittest.main(failfast=True, argv=[__file__] + argv)
