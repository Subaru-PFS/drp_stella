import os
import pickle
import sys
import tempfile
import types
import unittest

import astropy.units as u
import numpy as np

import lsst.utils.tests

from pfs.drp.stella.lsfProfile import diskProfile, diskSigma
from pfs.drp.stella.smoothSurface import DetectorCoords, SmoothSurface, fitSmoothSurface, supportedDegree
from pfs.drp.stella.armLsf import ArmLsf, FiberSpline, addBlur, gaussianEquivalentSigma
from pfs.drp.stella.fitLsfLines import fitDiskLine
from pfs.drp.stella.lsfLine import LsfLineSet, LsfLineFlag

display = None


def moments(pix, values):
    """Mean, variance and skewness of ``values`` sampled at ``pix``"""
    norm = np.sum(values)
    mean = np.sum(pix*values)/norm
    var = np.sum((pix - mean)**2*values)/norm
    skew = np.sum((pix - mean)**3*values)/norm/var**1.5
    return mean, var, skew


def constantSurface(name, value):
    """A `SmoothSurface` with a constant value"""
    return SmoothSurface(name, (0, 0), ((0.0, 4096.0), (0.0, 4176.0)), np.array([value]), {}, {})


def makeModel(radius=1.8, rms=0.65, S=0.1, K=0.5, length=4176, fiberId=(10, 20, 30)):
    """Make an `ArmLsf` with constant parameters"""
    fiberId = np.array(fiberId)
    surfaces = {name: constantSurface(name, value) for name, value in
                dict(radius=radius, rms=rms, S=S, K=K, centroid=0.0).items()}
    xCenter = FiberSpline.fromFunction(fiberId, length, 32, lambda ff, rows: 100.0*ff + 0.01*rows)
    wavelength = FiberSpline.fromFunction(fiberId, length, 32,
                                          lambda ff, rows: 600 + 0.05*rows + 1e-6*rows**2)
    return ArmLsf("r", 1, fiberId, length, surfaces, DetectorCoords(2048.0), xCenter, wavelength)


class LsfProfileTestCase(lsst.utils.tests.TestCase):
    """Tests for pfs.drp.stella.lsfProfile"""
    def testMoments(self):
        """The profile has unit area, first moment mu, and the expected variance"""
        pix = np.arange(-30, 31, dtype=float)
        radius, rms = 1.7, 0.6
        for mu in (0.0, 0.37, -0.81):
            values = diskProfile(pix, mu, radius, rms, extraction="boxcar")
            self.assertFloatsAlmostEqual(values.sum(), 1.0, atol=1.0e-10)
            mean, var, _ = moments(pix, values)
            self.assertFloatsAlmostEqual(mean, mu, atol=3.0e-5)   # quadrature over the disk
            # disk projected to a semicircle (r^2/4) + rms^2 + pixel integration (1/12)
            self.assertFloatsAlmostEqual(var, diskSigma(radius, rms)**2 + 1/12, rtol=2.0e-3)

    def testEdgeworth(self):
        """The Edgeworth terms keep the area and first moment, and S gives the skewness's sign"""
        pix = np.arange(-30, 31, dtype=float)
        for S in (-0.3, 0.3):
            values = diskProfile(pix, 0.2, 1.7, 0.6, [S, 0.4])
            self.assertFloatsAlmostEqual(values.sum(), 1.0, atol=1.0e-10)
            mean, _, skew = moments(pix, values)
            self.assertFloatsAlmostEqual(mean, 0.2, atol=3.0e-5)   # quadrature over the disk
            self.assertEqual(np.sign(skew), np.sign(S))

    def testLorentz(self):
        """Convolving with a Lorentzian keeps the area (to the dropped wings) and the first moment"""
        pix = np.arange(-40, 41, dtype=float)
        lorentz = 0.12
        core = diskProfile(pix, 0.3, 1.7, 0.6, [0.2, 0.5])
        values = diskProfile(pix, 0.3, 1.7, 0.6, [0.2, 0.5], lorentz=lorentz)
        # The Lorentzian's wings beyond 25 pixels are dropped
        self.assertFloatsAlmostEqual(values.sum(), 1.0 - 2*np.arctan(0.5*lorentz/25.0)/np.pi, atol=1.0e-4)
        mean, _, _ = moments(pix, values)
        self.assertFloatsAlmostEqual(mean, 0.3, atol=3.0e-5)
        # The wings: the Lorentzian adds ~ (lorentz/2/pi)/dx^2 per pixel far from the core
        far = (np.abs(pix - 0.3) > 8) & (np.abs(pix - 0.3) < 20)
        self.assertFloatsAlmostEqual((values - core)[far], 0.5*lorentz/np.pi/(pix[far] - 0.3)**2, rtol=0.1)
        self.assertFloatsAlmostEqual(diskProfile(pix, 0.3, 1.7, 0.6, [0.2, 0.5], lorentz=0.0), core, atol=0.0)

    def testHalo(self):
        """A halo keeps the area and first moment, and adds light in the wings"""
        pix = np.arange(-40, 41, dtype=float)
        core = diskProfile(pix, 0.3, 1.7, 0.6, [0.2, 0.5])
        values = diskProfile(pix, 0.3, 1.7, 0.6, [0.2, 0.5], haloFrac=0.03, haloWidth=2.2)
        self.assertFloatsAlmostEqual(values.sum(), 1.0, atol=1.0e-8)
        mean, var, _ = moments(pix, values)
        self.assertFloatsAlmostEqual(mean, 0.3, atol=5.0e-5)   # quadrature over the disk
        meanCore, varCore, _ = moments(pix, core)
        # variance adds linearly
        self.assertFloatsAlmostEqual(var - varCore, 0.03*(2.2**2 - 0.6**2), rtol=0.02)
        far = np.abs(pix - 0.3) > 5
        self.assertTrue(np.all(values[far] >= core[far]))


class LsfModelTestCase(lsst.utils.tests.TestCase):
    """Tests for pfs.drp.stella.lsfModel"""
    def setUp(self):
        self.model = makeModel()

    def testKernel(self):
        """A kernel is short, normalised, and has its first moment at the centre"""
        kernel = self.model.computeProfile(20, 1000.3, halfWidth=10)
        self.assertEqual(kernel.start, 990)
        self.assertEqual(len(kernel), 21)
        self.assertEqual(kernel.slice, slice(990, 1011))
        self.assertFloatsAlmostEqual(kernel.values.sum(), 1.0, atol=1.0e-12)
        self.assertGreater(kernel.norm, 0.999)
        self.assertFloatsAlmostEqual(np.sum(kernel.pixels*kernel.values), 1000.3, atol=1.0e-4)
        self.assertFloatsAlmostEqual(kernel.offsets, kernel.pixels - 1000.3, atol=0.0)

    def testWindow(self):
        """The window is symmetric about the centre: the fraction of each pixel within halfWidth"""
        unwindowed = self.model.computeProfile(20, 1000.3, halfWidth=20, normalize=False)
        kernel = self.model.computeProfile(20, 1000.3, halfWidth=10, normalize=False)
        expect = np.ones(21)
        expect[0] = 0.2
        expect[-1] = 0.8
        core = unwindowed.values[kernel.start - unwindowed.start:kernel.stop - unwindowed.start]
        np.testing.assert_allclose(kernel.values, core*expect, rtol=1.0e-12, atol=0.0)
        # An integer centre with an integer halfWidth has half-weighted end pixels
        kernel = self.model.computeProfile(20, 1000.0, halfWidth=10, normalize=False)
        unwindowed = self.model.computeProfile(20, 1000.0, halfWidth=20, normalize=False)
        self.assertEqual(kernel.slice, slice(990, 1011))
        expect = np.ones(21)
        expect[[0, -1]] = 0.5
        np.testing.assert_allclose(kernel.values, unwindowed.values[10:31]*expect, rtol=1.0e-12, atol=0.0)

    def testEdge(self):
        """A kernel at the end of the spectrum is clipped"""
        kernel = self.model.computeProfile(20, 2.0, halfWidth=10)
        self.assertEqual(kernel.start, 0)
        self.assertEqual(kernel.stop, 13)
        unwindowed = self.model.computeProfile(20, 2.0, halfWidth=20, normalize=False)
        expect = unwindowed.values[:13]*np.append(np.ones(12), 0.5)   # the end pixel is half-weighted
        np.testing.assert_allclose(kernel.values*kernel.norm, expect, rtol=1.0e-12, atol=0.0)
        self.assertLess(kernel.norm, 1.0)
        kernel = self.model.computeProfile(20, self.model.length - 1.5, halfWidth=10)
        self.assertEqual(kernel.stop, self.model.length)
        with self.assertRaises(ValueError):
            self.model.computeProfile(20, -50.0, halfWidth=10)
        with self.assertRaises(KeyError):
            self.model.computeProfile(21, 1000.0)

    def testExtract(self):
        """The kernel extracts the matching slice of a spectrum"""
        length = self.model.length
        flux = np.arange(3*length, dtype=float).reshape(3, length)
        spectra = types.SimpleNamespace(fiberId=self.model.fiberId, flux=flux)
        kernel = self.model.computeProfile(20, 1234.5)
        self.assertFloatsEqual(kernel.extract(flux[1]), flux[1, kernel.start:kernel.stop])
        self.assertFloatsEqual(kernel.extractFrom(spectra, "flux"), flux[1, kernel.start:kernel.stop])

    def testWavelength(self):
        """A kernel at a wavelength has its centre there, and its pixels' wavelengths"""
        rows = np.arange(self.model.length, dtype=float)
        wavelength = 600 + 0.05*rows + 1e-6*rows**2
        kernel = self.model.computeProfileAtWavelength(20, 700.0)
        self.assertFloatsAlmostEqual(np.interp(kernel.center, rows, wavelength), 700.0, atol=1.0e-6)
        self.assertFloatsAlmostEqual(kernel.wavelength.to_value(u.nm), wavelength[kernel.slice], atol=1.0e-6)

    def testKernels(self):
        """The stacked kernels match the individual ones"""
        centers = np.array([500.2, 1500.7, 3.0])
        kernels = self.model.computeProfiles(30, centers, halfWidth=8)
        self.assertEqual(kernels.values.shape, (3, 18))
        self.assertFloatsAlmostEqual(kernels.values.sum(axis=1), 1.0, atol=1.0e-12)
        for ii, cc in enumerate(centers):
            single = self.model.computeProfile(30, cc, halfWidth=8)
            stacked = kernels[ii]
            self.assertFloatsEqual(stacked.values[single.start - stacked.start:single.stop - stacked.start],
                                   single.values)
            self.assertEqual(stacked.values.sum(), single.values.sum())
        self.assertTrue(np.all(kernels.values[2, :5] == 0))   # off the start of the row

    def testParameters(self):
        """getParameters returns the surfaces' values"""
        params = self.model._parameterValues([10, 20], [100.0, 200.0])
        self.assertFloatsAlmostEqual(params["radius"], 1.8, atol=1.0e-12)
        self.assertFloatsAlmostEqual(params["K"], 0.5, atol=1.0e-12)
        self.assertFloatsAlmostEqual(params["x"], [1001.0, 2002.0], atol=1.0e-6)
        self.assertFloatsAlmostEqual(params["sigma"], diskSigma(1.8, 0.65), atol=1.0e-12)
        self.assertGreater(self.model.computeFwhm(20, 1000.0), 2*diskSigma(1.8, 0.65))

    def testParameterTable(self):
        """Claude: getParameters gives a table with units, and parameters describes them"""
        table = self.model.getParameters([10, 20], [100.0, 200.0]*u.pix)
        self.assertEqual(len(table), 2)
        self.assertEqual(table["radius"].unit, u.pix)
        self.assertEqual(table["K"].unit, u.dimensionless_unscaled)
        self.assertFloatsAlmostEqual(table["radius"].to_value(u.pix), 1.8, atol=1.0e-12)
        self.assertFloatsAlmostEqual(table["row"].to_value(u.pix), [100.0, 200.0], atol=0)
        for name, param in self.model.parameters.items():
            self.assertIn(name, table.colnames)
            self.assertEqual(table[name].unit, param.unit)
            self.assertGreater(len(param.doc), 0)

    def testGaussianEquivalentSolver(self):
        """Claude: the Gaussian equivalent of a Gaussian is itself, whatever the method"""
        step = 0.02
        offsets = np.arange(-600, 601)*step
        for sigma in (0.7, 1.3):
            gauss = 3.0*np.exp(-0.5*(offsets/sigma)**2)       # normalisation doesn't matter
            for method, kwargs in (("fit", {}), ("fit", dict(intrinsicWidth=0.8)), ("moment", {})):
                ss, amp = gaussianEquivalentSigma(gauss[None, :], step, method, **kwargs)
                self.assertFloatsAlmostEqual(ss, sigma, rtol=2.0e-4)
                self.assertFloatsAlmostEqual(amp, 1.0, rtol=1.0e-4)
        # A semicircle (a disk's projection) of radius r: variance r^2/4; the fit is wider than the moment
        radius = 2.0
        semicircle = np.sqrt(np.clip(1 - (offsets/radius)**2, 0.0, None))
        moment, _ = gaussianEquivalentSigma(semicircle[None, :], step, "moment")
        fit, amp = gaussianEquivalentSigma(semicircle[None, :], step, "fit")
        self.assertFloatsAlmostEqual(moment, radius/2, rtol=1.0e-3)
        self.assertGreater(fit[0], moment[0])
        self.assertGreater(amp[0], 1.0)
        with self.assertRaises(ValueError):
            gaussianEquivalentSigma(semicircle[None, :], step, "fwhm")

    def testGaussianSigma(self):
        """Claude: the model's Gaussian-equivalent rms, in pixels and nm"""
        model = self.model
        moment = model.computeGaussianSigma(20, 1000.0, "moment", integrated=False)
        integrated = model.computeGaussianSigma(20, 1000.0, "moment")
        self.assertFloatsAlmostEqual(integrated**2, moment**2 + 1/12, rtol=2.0e-3)
        boxcar = makeModel()
        boxcar.extraction = "boxcar"     # diskSigma is the boxcar-extracted disk's (r^2/4 + rms^2)
        self.assertFloatsAlmostEqual(boxcar.computeGaussianSigma(20, 1000.0, "moment", integrated=False),
                                     diskSigma(1.8, 0.65), rtol=2.0e-3)
        fit, amp = model.computeGaussianSigma(20, 1000.0, returnAmplitude=True)
        self.assertGreater(fit, integrated)          # the disk's broad shoulders
        self.assertLess(abs(amp - 1.0), 0.05)
        # A wide feature takes the fit to the moment
        wide = model.computeGaussianSigma(20, 1000.0, intrinsicWidth=5.0)
        self.assertFloatsAlmostEqual(wide, integrated, rtol=1.0e-2)
        # Vectorised, with the nodes interpolated; the parameters are constant, so it matches the direct value
        rows = np.array([[100.0, 1000.5, 3999.0], [10.0, 2000.0, 4100.0]])
        many = model.computeGaussianSigma([[10], [30]], rows)
        self.assertEqual(many.shape, rows.shape)
        self.assertFloatsAlmostEqual(many, fit, rtol=1.0e-6)
        self.assertFloatsAlmostEqual(model.computeGaussianSigma(20, 1000.0, nodeSpacing=0), fit, rtol=1.0e-6)
        # In nm: times the dispersion, 0.05 + 2e-6*row nm/pixel
        lam = 600 + 0.05*1000.0 + 1e-6*1000.0**2
        sigmaNm = model.computeGaussianSigmaAtWavelength(20, lam)
        self.assertFloatsAlmostEqual(sigmaNm, fit*(0.05 + 2e-6*1000.0), rtol=1.0e-4)
        with self.assertRaises(KeyError):
            model.computeGaussianSigma(999, 1000.0)

    def testLorentz(self):
        """A model with a Lorentzian has broader wings"""
        model = makeModel()
        model.surfaces["lorentz"] = constantSurface("lorentz", 0.12)
        self.assertIn("lorentz", model.parameters)
        self.assertFloatsAlmostEqual(model._parameterValues(20, 1000.0)["lorentz"], 0.12, atol=1.0e-12)
        kernel = model.computeProfile(20, 1000.3, halfWidth=10)
        core = self.model.computeProfile(20, 1000.3, halfWidth=10)
        self.assertLess(kernel.norm, core.norm)
        # The window is symmetric about the centre, so the truncated wings hardly shift the first moment
        self.assertFloatsAlmostEqual(np.sum(kernel.pixels*kernel.values), 1000.3, atol=2.0e-4)
        self.assertGreater(kernel.values[0], core.values[0])
        self.assertGreater(model.computeFwhm(20, 1000.0), self.model.computeFwhm(20, 1000.0))

    def testEngineeringFibres(self):
        """Engineering fibres get the science fibres' radius times iisRadiusScale; nothing else changes"""
        model = makeModel()
        model.engineeringFiberId = np.array([20])
        model.iisRadiusScale = constantSurface("iisRadiusScale", 0.5)
        eng = model._parameterValues(20, 1000.0)
        sci = model._parameterValues(10, 1000.0)
        self.assertFloatsAlmostEqual(eng["radius"], 0.5*sci["radius"], rtol=1.0e-12)
        self.assertFloatsAlmostEqual(eng["rms"], sci["rms"], rtol=1.0e-12)
        both = model._parameterValues([10, 20], [1000.0, 1000.0])
        self.assertFloatsAlmostEqual(both["radius"], [sci["radius"], eng["radius"]], rtol=1.0e-12)
        self.assertLess(model.computeFwhm(20, 1000.0), model.computeFwhm(10, 1000.0))
        copy = pickle.loads(pickle.dumps(model))
        self.assertFloatsEqual(copy.computeProfile(20, 1000.3).values,
                               model.computeProfile(20, 1000.3).values)
        # ... and their halo fraction times iisHaloScale
        model.surfaces["haloFrac"] = constantSurface("haloFrac", 0.02)
        model.surfaces["haloWidth"] = constantSurface("haloWidth", 2.5)
        model.iisHaloScale = constantSurface("iisHaloScale", 1.5)
        self.assertFloatsAlmostEqual(model._parameterValues(20, 1000.0)["haloFrac"], 0.03, rtol=1.0e-12)
        self.assertFloatsAlmostEqual(model._parameterValues(10, 1000.0)["haloFrac"], 0.02, rtol=1.0e-12)
        # Claude: ... and their blur kernel convolved with iisExtraBlur
        model.iisExtraBlur = (0.09, 0.002)
        eng, sci = model._parameterValues(20, 1000.0), model._parameterValues(10, 1000.0)
        rms, (S, K) = addBlur(sci["rms"], [sci["S"], sci["K"]], 0.09, 0.002)
        self.assertFloatsAlmostEqual(eng["rms"], rms, rtol=1.0e-12)
        self.assertFloatsAlmostEqual(eng["K"], K, rtol=1.0e-12)
        self.assertFloatsAlmostEqual(eng["S"], S, rtol=1.0e-12)
        self.assertFloatsAlmostEqual(model._parameterValues(10, 1000.0)["rms"], sci["rms"], rtol=1.0e-12)

    def testFiberGroups(self):
        """Claude: a fibre's group offset (e.g. its MTP sub-bundle) is added to the surface"""
        model = makeModel()
        rms = model._parameterValues(10, 1000.0)["rms"]
        model.surfaces["rms"].offsets["mtp"] = {"U3-1": (0.0, 0.0), "D1-3": (-0.02, 0.001)}
        model.fiberGroups = {"mtp": {10: "D1-3", 20: "U3-1"}}
        self.assertFloatsAlmostEqual(model._parameterValues(10, 1000.0)["rms"], rms - 0.02, rtol=1.0e-12)
        both = model._parameterValues([10, 20], [1000.0, 1000.0])["rms"]
        self.assertFloatsAlmostEqual(both, [rms - 0.02, model._parameterValues(20, 1000.0)["rms"]],
                                     rtol=1.0e-12)
        copy = pickle.loads(pickle.dumps(model))
        self.assertFloatsAlmostEqual(copy._parameterValues(10, 1000.0)["rms"], rms - 0.02, rtol=1.0e-12)
        # Re-centring keeps the grouped fibres' values, and gives an ungrouped fibre the mean offset
        model.fiberGroups["mtp"][30] = ""
        before = model._parameterValues([10, 20], [1000.0, 1000.0])["rms"]
        ungrouped = model._parameterValues(30, 1000.0)["rms"]
        model.surfaces["rms"].recentre("mtp", {"U3-1": 3.0, "D1-3": 1.0})
        self.assertFloatsAlmostEqual(model._parameterValues([10, 20], [1000.0, 1000.0])["rms"], before,
                                     atol=1.0e-12)
        self.assertFloatsAlmostEqual(model._parameterValues(30, 1000.0)["rms"], ungrouped - 0.005,
                                     atol=1.0e-12)

    def testLampAverage(self):
        """Claude: per-visit offsets recentred to average zero over the lamps, each lamp counting once"""
        from pfs.drp.stella.pipelines.fitLsf import FitLsfTask
        lamps = {1: "Ne", 2: "Ar", 3: "Ar", 4: "Kr"}
        weights = FitLsfTask.lampWeights(["1", "2", "2", "3", "4", "4"], lamps)
        self.assertEqual(weights, {"1": 1.0, "2": 0.5, "3": 0.5, "4": 1.0})
        # A constant surface with an offset per visit; the fit leaves the most populous visit at zero
        rng = np.random.default_rng(12345)
        visits = np.repeat(["1", "2", "3", "4"], [60, 50, 50, 50])
        truth = {"1": 1.0, "2": 1.2, "3": 1.3, "4": 1.1}
        uu, vv = rng.uniform(-1, 1, (2, visits.size))
        value = np.array([truth[vis] for vis in visits]) + rng.normal(0.0, 0.01, visits.size)
        surface, _, _ = fitSmoothSurface(uu, vv, value, np.full(visits.size, 0.01), 0,
                                         domain=((-1, 1), (-1, 1)), groups=dict(visit=visits))
        self.assertEqual(surface.getOffset("visit", "1"), 0.0)
        before = {vis: surface(0.0, 0.0) + surface.getOffset("visit", vis) for vis in truth}
        weights = FitLsfTask.lampWeights(visits, lamps)
        surface.recentre("visit", weights)
        # Each visit's values are unchanged; the offsets average zero over the lamps
        for vis in truth:
            self.assertFloatsAlmostEqual(surface(0.0, 0.0) + surface.getOffset("visit", vis), before[vis],
                                         atol=1.0e-12)
        self.assertFloatsAlmostEqual(sum(ww*surface.getOffset("visit", vis) for vis, ww in weights.items()),
                                     0.0, atol=1.0e-12)
        mean = (truth["1"] + 0.5*(truth["2"] + truth["3"]) + truth["4"])/3
        self.assertFloatsAlmostEqual(surface(0.0, 0.0), mean, atol=5.0e-3)

    def testZeroMeanOffsets(self):
        """Per-visit offsets fitted with a zero weighted mean; a visit with no weight has no offset"""
        rng = np.random.default_rng(54321)
        visits = np.repeat(["1", "2", "3", "4", "5"], [60, 50, 50, 50, 20])
        truth = {"1": 1.0, "2": 1.2, "3": 1.3, "4": 1.1}
        weights = {"1": 1.0, "2": 0.5, "3": 0.5, "4": 1.0}       # visit 5 (too few lines) has no weight
        mean = sum(ww*truth[vis] for vis, ww in weights.items())/sum(weights.values())
        truth["5"] = mean
        uu, vv = rng.uniform(-1, 1, (2, visits.size))
        value = np.array([truth[vis] for vis in visits]) + rng.normal(0.0, 0.01, visits.size)
        surface, _, _ = fitSmoothSurface(uu, vv, value, np.full(visits.size, 0.01), 0,
                                         domain=((-1, 1), (-1, 1)), groups=dict(visit=visits),
                                         zeroMean=dict(visit=weights))
        self.assertIsNone(surface.reference["visit"])
        self.assertNotIn("5", surface.offsets["visit"])
        self.assertEqual(surface.getOffset("visit", "5"), 0.0)
        self.assertFloatsAlmostEqual(sum(ww*surface.getOffset("visit", vis) for vis, ww in weights.items()),
                                     0.0, atol=1.0e-12)
        self.assertFloatsAlmostEqual(surface(0.0, 0.0), mean, atol=3.0e-3)
        for vis in weights:
            self.assertFloatsAlmostEqual(surface(0.0, 0.0) + surface.getOffset("visit", vis), truth[vis],
                                         atol=5.0e-3)
            self.assertGreater(surface.offsets["visit"][vis][1], 0.0)

    def testHaloBound(self):
        """Halo fits that stop just below the bound count as at the bound"""
        from pfs.drp.stella.fitLsfLines import MAX_HALO_FRAC
        from pfs.drp.stella.pipelines.fitLsf import FitLsfTask
        atBound = FitLsfTask.atHaloBound([0.05, MAX_HALO_FRAC - 0.01, MAX_HALO_FRAC - 4.0e-5, MAX_HALO_FRAC,
                                          np.nan])
        self.assertEqual(atBound.tolist(), [False, False, True, True, False])

    def testSurfaceDegreeFallback(self):
        """Too few lines for the requested degree: the degree is lowered, not an exception"""
        from pfs.drp.stella.pipelines.fitLsf import FitLsfTask
        task = FitLsfTask()
        rng = np.random.default_rng(2092)
        num = 12                                        # fewer than the 20 coefficients of degree (4, 3)
        uu, vv = rng.uniform(-1, 1, (2, num))
        value = 0.03 + 0.01*uu + rng.normal(0.0, 1.0e-4, num)
        surface, used, _, degree = task.fitOneSurface(uu, vv, value, np.full(num, 1.0e-4), (4, 3),
                                                      ((-1, 1), (-1, 1)), "haloFrac", {}, None)
        self.assertLess((degree[0] + 1)*(degree[1] + 1), used.sum())
        self.assertEqual(surface.degree, degree)
        self.assertFloatsAlmostEqual(surface(0.5, 0.0), 0.035, atol=1.0e-3)
        with self.assertRaises(RuntimeError):
            task.fitOneSurface(uu[:1], vv[:1], value[:1], np.full(1, 1.0e-4), (4, 3), ((-1, 1), (-1, 1)),
                               "haloFrac", {}, None)

    def testAddBlur(self):
        """Claude: cumulants add under convolution"""
        # A top hat of width w (variance w^2/12, kappa4 -w^4/120) convolved with a Gaussian of rms g
        w, g = 2.0, 0.5
        rms, (S, K) = addBlur(w/np.sqrt(12), [0.0, -1.2], g**2)
        self.assertFloatsAlmostEqual(rms, np.sqrt(w**2/12 + g**2), rtol=1.0e-12)
        self.assertFloatsAlmostEqual(K, (-w**4/120)/(w**2/12 + g**2)**2, rtol=1.0e-12)
        self.assertEqual(S, 0.0)
        # ... and a Gaussian convolved with the top hat (as the extra kernel)
        rms, (S, K) = addBlur(g, [0.0, 0.0], w**2/12, -w**4/120)
        self.assertFloatsAlmostEqual(K, (-w**4/120)/(w**2/12 + g**2)**2, rtol=1.0e-12)
        # The skewness scales with the rms
        rms, (S, K) = addBlur(1.0, [0.5, 0.0], 1.0)
        self.assertFloatsAlmostEqual(addBlur(1.0, [0.0], -0.36)[0], 0.8, rtol=1.0e-12)   # narrower
        self.assertFloatsAlmostEqual(S, 0.5/2**1.5, rtol=1.0e-12)

    def testModelHalo(self):
        """A model with a halo puts more light in the kernel's wings, keeping its first moment"""
        model = makeModel()
        model.surfaces["haloFrac"] = constantSurface("haloFrac", 0.03)
        model.surfaces["haloWidth"] = constantSurface("haloWidth", 2.2)
        params = model._parameterValues(20, 1000.0)
        self.assertFloatsAlmostEqual(params["haloFrac"], 0.03, atol=1.0e-12)
        kernel = model.computeProfile(20, 1000.3, halfWidth=10)
        core = self.model.computeProfile(20, 1000.3, halfWidth=10)
        self.assertFloatsAlmostEqual(np.sum(kernel.pixels*kernel.values), 1000.3, atol=1.0e-4)
        self.assertGreater(kernel.values[2], core.values[2])
        copy = pickle.loads(pickle.dumps(model))
        self.assertFloatsEqual(copy.computeProfile(20, 1000.3).values,
                               model.computeProfile(20, 1000.3).values)

    def testPickle(self):
        """The model can be pickled"""
        copy = pickle.loads(pickle.dumps(self.model))
        self.assertFloatsEqual(copy.computeProfile(20, 1000.3).values,
                               self.model.computeProfile(20, 1000.3).values)
        self.assertFloatsEqual(copy.wavelength(20, [1.0, 2.5]), self.model.wavelength(20, [1.0, 2.5]))


class FitLsfLinesTestCase(lsst.utils.tests.TestCase):
    """Tests for pfs.drp.stella.fitLsfLines"""
    def testFitDiskLine(self):
        """We recover the parameters of a simulated line"""
        rng = np.random.default_rng(12345)
        length = 200
        pix = np.arange(length, dtype=float)
        wavelength = 700 + 0.07*pix
        radius, rms, S, K = 1.8, 0.65, 0.3, 0.8
        # The lines are 0.3 pixels from their catalogue positions (an error in the wavelength solution)
        center, flux = 100.3, 1.0e5
        companion = 105.1                                  # catalogue position
        model = (flux*diskProfile(pix, center, radius, rms, [S, K])
                 + 0.1*flux*diskProfile(pix, companion + 0.3, radius, rms, [S, K]) + 50.0 + 0.1*pix)
        variance = model + 10.0**2
        data = model + rng.normal(size=length)*np.sqrt(variance)
        fit = fitDiskLine(wavelength, data, variance, 700 + 0.07*100.0, blurOrder=4,
                          companions=[700 + 0.07*companion])
        self.assertTrue(fit.success)
        for value, error, truth in [(fit.pixel, fit.pixelErr, center), (fit.radius, fit.radiusErr, radius),
                                    (fit.rms, fit.rmsErr, rms), (fit.cumulants[0], fit.cumulantsErr[0], S),
                                    (fit.cumulants[1], fit.cumulantsErr[1], K),
                                    (fit.amplitude, fit.amplitudeErr, flux)]:
            self.assertLess(abs(value - truth), 5*error)
        self.assertLess(fit.chi2/fit.ndof, 2.0)

        pinned = fitDiskLine(wavelength, data, variance, 700 + 0.07*100.0, blurOrder=4,
                             companions=[700 + 0.07*companion], fixCentre=center + 0.01)
        self.assertTrue(pinned.pinned)
        self.assertEqual(fit.lorentz, 0.0)
        self.assertEqual(pinned.pixel, center + 0.01)
        self.assertEqual(pinned.pixelErr, 0.0)

    def testFitLorentz(self):
        """We recover the Lorentzian of a simulated line"""
        rng = np.random.default_rng(2468)
        length = 200
        pix = np.arange(length, dtype=float)
        wavelength = 700 + 0.07*pix
        radius, rms, S, K, lorentz = 1.8, 0.65, 0.3, 0.8, 0.15
        center, flux = 100.3, 3.0e5
        model = flux*diskProfile(pix, center, radius, rms, [S, K], lorentz=lorentz) + 50.0
        variance = model + 10.0**2
        data = model + rng.normal(size=length)*np.sqrt(variance)
        fit = fitDiskLine(wavelength, data, variance, 700 + 0.07*100.0, blurOrder=4, fitLorentz=True)
        self.assertTrue(fit.success)
        self.assertLess(abs(fit.lorentz - lorentz), 5*fit.lorentzErr)
        self.assertLess(fit.lorentzErr, 0.03)
        self.assertLess(abs(fit.pixel - center), 5*fit.pixelErr)

    def testFitHalo(self):
        """We recover the halo of a simulated line"""
        rng = np.random.default_rng(97531)
        length = 200
        pix = np.arange(length, dtype=float)
        wavelength = 700 + 0.07*pix
        radius, rms, S, K, haloFrac, haloWidth = 1.8, 0.65, 0.3, 0.8, 0.04, 2.3
        center, flux = 100.3, 1.0e6
        model = 50.0 + flux*diskProfile(pix, center, radius, rms, [S, K], haloFrac=haloFrac,
                                        haloWidth=haloWidth)
        variance = model + 10.0**2
        data = model + rng.normal(size=length)*np.sqrt(variance)
        fit = fitDiskLine(wavelength, data, variance, 700 + 0.07*100.0, blurOrder=4, fitHalo=True,
                          halfWindow=16)
        self.assertTrue(fit.success)
        self.assertLess(abs(fit.haloFrac - haloFrac), 5*fit.haloFracErr)
        self.assertLess(abs(fit.haloWidth - haloWidth), 5*fit.haloWidthErr)
        self.assertLess(fit.chi2/fit.ndof, 2.0)

    def testFixShape(self):
        """With the blur kernel held fixed, the radius of a narrower disk is recovered"""
        rng = np.random.default_rng(8642)
        length = 200
        pix = np.arange(length, dtype=float)
        wavelength = 700 + 0.07*pix
        radius, rms, S, K = 0.95, 0.65, 0.3, 0.8                # a small (IIS-like) fibre image
        center, flux = 100.3, 3.0e5
        model = 50.0 + flux*diskProfile(pix, center, radius, rms, [S, K])
        variance = model + 10.0**2
        data = model + rng.normal(size=length)*np.sqrt(variance)
        fit = fitDiskLine(wavelength, data, variance, 700 + 0.07*100.0, blurOrder=4, fixShape=(rms, [S, K]))
        self.assertTrue(fit.success)
        self.assertEqual(fit.rms, rms)
        self.assertFloatsAlmostEqual(fit.cumulants, [S, K], atol=1.0e-12)
        self.assertEqual(fit.rmsErr, 0.0)
        self.assertLess(abs(fit.radius - radius), 5*fit.radiusErr)
        self.assertLess(abs(fit.pixel - center), 5*fit.pixelErr)

        # Claude: with the radius held fixed too, only the centre, amplitude and continuum are free
        fit = fitDiskLine(wavelength, data, variance, 700 + 0.07*100.0, blurOrder=4, fixShape=(rms, [S, K]),
                          fixRadius=radius)
        self.assertTrue(fit.success)
        self.assertFloatsAlmostEqual(fit.radius, radius, rtol=1.0e-12)
        self.assertEqual(fit.radiusErr, 0.0)
        self.assertLess(abs(fit.pixel - center), 5*fit.pixelErr)

    def testFixCentre(self):
        """A fixed centre is reported with zero error, and the other parameters are still fit"""
        rng = np.random.default_rng(1357)
        pix = np.arange(200, dtype=float)
        wavelength = 700 + 0.07*pix
        model = 50.0 + 1.0e5*diskProfile(pix, 100.3, 1.8, 0.65, [0.3, 0.8])
        data = model + rng.normal(size=200)*np.sqrt(model + 100.0)
        fit = fitDiskLine(wavelength, data, model + 100.0, 707.0, blurOrder=4, fixCentre=100.3)
        self.assertTrue(fit.success and fit.pinned)
        self.assertEqual(fit.pixel, 100.3)
        self.assertEqual(fit.pixelErr, 0.0)
        self.assertLess(abs(fit.radius - 1.8), 5*fit.radiusErr)


class SmoothSurfaceTestCase(lsst.utils.tests.TestCase):
    """Tests for pfs.drp.stella.smoothSurface"""
    def testFit(self):
        """We recover a surface and per-group offsets"""
        rng = np.random.default_rng(54321)
        num = 2000
        u = rng.uniform(0, 4000, num)
        v = rng.uniform(0, 4000, num)
        group = np.where(u < 2000, "a", "b")
        truth = 1.0 + 1.0e-4*u - 2.0e-5*v + 0.05*(group == "b")
        value = truth + rng.normal(0, 0.01, num)
        value[:5] += 1.0                                   # outliers
        surface, used, residual = fitSmoothSurface(u, v, value, np.full(num, 0.01), 1,
                                                   domain=((0, 4000), (0, 4000)), groups=dict(element=group))
        self.assertFalse(np.any(used[:5]))
        self.assertEqual(surface.reference["element"], "b" if np.sum(group == "b") > num/2 else "a")
        model = surface.evaluate(u, v, element=group)
        self.assertLess(np.std(model - truth), 0.002)
        self.assertFloatsAlmostEqual(residual, value - model, atol=1.0e-10)
        self.assertFloatsAlmostEqual(surface.chi2/surface.ndof, 1.0, atol=0.15)

    def testSupportedDegree(self):
        """The coverage guard lowers the degree where there are large gaps"""
        domain = (0.0, 4000.0)
        even = np.linspace(100, 3900, 40)
        self.assertEqual(supportedDegree(even, domain, 4), 4)
        clustered = np.concatenate([np.linspace(3000, 3900, 30), [800, 1400, 1900]])   # a gap of 1100
        self.assertEqual(supportedDegree(clustered, domain, 4), 2)            # 4000/(2 + 1) > 1100 > 4000/4
        self.assertEqual(supportedDegree(clustered, domain, 4, factor=1.5), 4)
        self.assertEqual(supportedDegree([3000.0], domain, 3), 0)

    def testCoords(self):
        """DetectorCoords: identity for a monolithic detector; affine on the right CCD"""
        identity = DetectorCoords(2048.0)
        self.assertFalse(identity.isDivided)
        self.assertFloatsEqual(np.array(identity([10.0, 3000.0], [5.0, 6.0])), [[10.0, 3000.0], [5.0, 6.0]])
        affine = np.array([[1.0, 0.0], [0.0, 1.0], [70.0, 1.0]])
        coords = DetectorCoords(2048.0, affine)
        self.assertTrue(coords.isDivided)
        self.assertFloatsEqual(np.array(coords([10.0, 3000.0], [5.0, 6.0])), [[10.0, 3070.0], [5.0, 7.0]])
        copy = pickle.loads(pickle.dumps(coords))
        self.assertFloatsEqual(copy.affine, affine)


class LsfLineSetTestCase(lsst.utils.tests.TestCase):
    """Tests for pfs.drp.stella.LsfLineSet"""
    def testFits(self):
        """FITS I/O round trip"""
        num = 5
        columns = {name: np.zeros(num, dtype=column.dtype if column.dtype is not str else object)
                   for name, column in LsfLineSet.DamdClass.getSchemaDict().items()}
        columns["fiberId"] = np.arange(num, dtype=np.int32)
        columns["radius"] = np.linspace(1.5, 2.0, num).astype(np.float32)
        columns["description"] = np.array(["NeI"]*num, dtype=object)
        columns["transition"] = np.array(["2p->1s"]*num, dtype=object)
        columns["flag"] = np.array([0, LsfLineFlag.BROAD, LsfLineFlag.PINNED, 0, LsfLineFlag.SATURATED],
                                   dtype=np.int32)
        lines = LsfLineSet.fromColumns(**columns)
        with tempfile.TemporaryDirectory() as tmpdir:
            filename = os.path.join(tmpdir, "lsfLines.fits")
            lines.writeFits(filename)
            copy = LsfLineSet.readFits(filename)
        self.assertEqual(len(copy), num)
        self.assertFloatsEqual(copy.radius, lines.radius)
        self.assertFloatsEqual(copy.flag, lines.flag)
        self.assertEqual(list(copy.description), ["NeI"]*num)
        self.assertEqual(LsfLineFlag.rejected("rms"), LsfLineFlag.REJECTED_RMS)


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    setup_module(sys.modules["__main__"])
    from argparse import ArgumentParser
    parser = ArgumentParser(__file__)
    parser.add_argument("--display", help="Display to use")
    args = parser.parse_args()
    display = args.display
    unittest.main(failfast=True, argv=[__file__])
