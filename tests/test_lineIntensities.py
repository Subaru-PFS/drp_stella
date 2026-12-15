from types import SimpleNamespace

import astropy.io.fits
import numpy as np
import pandas as pd

import lsst.utils.tests

from pfs.datamodel import Identity, MaskHelper, PfsMerged
from pfs.drp.stella.lsf import GaussianLsf
from pfs.drp.stella.referenceLine import ReferenceLineSet, ReferenceLineSource
from pfs.drp.stella.lineLists.intensities import (fitLineIntensities, updateLineIntensities, combineFibres,
                                                  integratedFluxes, scaleUnmeasured, mergedExpTime,
                                                  perSecond, saturatedFraction, usableFibers,
                                                  unmarkUnmeasured)
from pfs.datamodel import FiberStatus
from pfs.drp.stella.tests.utils import runTests

display = None
EMPIRICAL = int(ReferenceLineSource.EMPIRICAL_INTENSITY)


def makeLineList(wavelengths, intensity=1.0, description="NeI", source=2):
    """Write and read back a minimal line list"""
    with lsst.utils.tests.getTempFilePath(".txt") as filename:
        with open(filename, "w") as fd:
            for wl in wavelengths:
                fd.write(f"{wl:.5f} {intensity} {description} 0 UNKNOWN {source}\n")
        return ReferenceLineSet.fromLineList(filename)


class FakeArmButler:
    """Just enough of a butler for mergedExpTime: pfsArm refs whose files have a CONFIG HDU"""
    def __init__(self, paths):
        refs = [SimpleNamespace(path=path) for path in paths]
        self.registry = SimpleNamespace(queryDatasets=lambda *args, **kwargs: refs)

    def getURI(self, ref):
        return SimpleNamespace(ospath=ref.path)


def writeArmConfig(path, expTime):
    """Write a file with just the CONFIG HDU of a pfsArm"""
    column = astropy.io.fits.Column(name="expTime", format="D", array=[expTime])
    hdus = [astropy.io.fits.PrimaryHDU(), astropy.io.fits.BinTableHDU.from_columns([column], name="CONFIG")]
    astropy.io.fits.HDUList(hdus).writeto(path)


class LineIntensitiesTestCase(lsst.utils.tests.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(12345)

    def testFitLineIntensities(self):
        """Recover the fluxes of synthetic lines on a continuum, with correct errors"""
        length = 3000
        wavelength = np.linspace(600.0, 900.0, length)
        lsf = GaussianLsf(length, 1.2)
        lam = np.round(np.sort(self.rng.uniform(605, 895, 40)), 5)   # as stored in a line list
        lines = makeLineList(lam)
        truth = 10**self.rng.uniform(2, 4, size=lam.size)
        pixel = np.interp(lam, wavelength, np.arange(length))
        flux = 50 + 20*np.sin(wavelength/30.0)
        for pp, ff in zip(pixel, truth):
            arr = lsf.computeArray(pp)
            flux += ff*arr/arr.sum()
        variance = flux.copy()
        flux += self.rng.normal(size=length)*np.sqrt(variance)
        flux[1500:1505] = np.nan

        newLines, result, model, continuum = fitLineIntensities(wavelength, flux, lsf, lines, variance,
                                                                rescale=False)
        index = {ll: ii for ii, ll in enumerate(lam)}
        tt = truth[[index[ll] for ll in result.wavelength]]
        iso = (result.fitted & (result.group < 0)).to_numpy()
        self.assertGreater(iso.sum(), 25)
        chi = (result.flux.to_numpy()[iso] - tt[iso])/result.fluxErr.to_numpy()[iso]
        self.assertLess(abs(np.mean(chi)), 0.6)
        self.assertLess(abs(np.std(chi) - 1), 0.4)

        # EMPIRICAL_INTENSITY is set exactly on the fitted lines
        fitted = result.fitted.to_numpy()
        source = newLines.data.source.to_numpy()[[index[ll] for ll in result.wavelength]]
        self.assertTrue(np.all(source[fitted] & EMPIRICAL))
        self.assertFalse(np.any(source[~fitted] & EMPIRICAL))

        # lamMax: lines beyond it keep their catalogue intensity and source
        newCut, _, _, _ = fitLineIntensities(wavelength, flux, lsf, lines, variance, lamMax=800.0,
                                             rescale=False)
        red = lam > 800
        np.testing.assert_array_equal(newCut.data.intensity.to_numpy()[red],
                                      lines.data.intensity.to_numpy()[red])
        np.testing.assert_array_equal(newCut.data.source.to_numpy()[red], lines.data.source.to_numpy()[red])

    def testUpdateLineIntensities(self):
        """Inverse-variance combination across arms, global scale, and source flags"""
        lines = makeLineList([400.0, 650.0, 900.0, 950.0])
        columns = ["wavelength", "description", "flux", "fluxErr", "fitted"]
        armB = pd.DataFrame([[400.0, "NeI", 100.0, 1.0, True],
                             [650.0, "NeI", 200.0, 4.0, True]], columns=columns)
        armR = pd.DataFrame([[650.0, "NeI", 260.0, 3.0, True],
                             [900.0, "NeI", 50.0, 2.0, True]], columns=columns)
        newLines, combined = updateLineIntensities(lines, [armB, armR], scale=2.0)
        w = np.array([1/16, 1/9])
        expect650 = np.sum(w*np.array([200.0, 260.0]))/np.sum(w)
        byLam = {round(ll.wavelength, 3): ll for ll in newLines.rows}
        self.assertFloatsAlmostEqual(byLam[400.0].intensity, 200.0, rtol=1e-9)
        self.assertFloatsAlmostEqual(byLam[650.0].intensity, 2*expect650, rtol=1e-9)
        self.assertEqual(int(combined.loc[combined.wavelength == 650.0, "nArm"].iloc[0]), 2)
        self.assertEqual(byLam[950.0].intensity, 1.0)   # never fitted: keeps the catalogue value
        self.assertTrue(byLam[400.0].source & EMPIRICAL)
        self.assertFalse(byLam[950.0].source & EMPIRICAL)

    def testCombineFibres(self):
        """Quartz normalisation removes per-fibre throughput, and outlying fibres are clipped"""
        nFiber, length = 20, 100
        wavelength = np.tile(np.linspace(600, 610, length), (nFiber, 1))
        throughput = self.rng.uniform(0.5, 1.5, nFiber)[:, np.newaxis]
        intrinsic = 1000 + 100*np.sin(np.arange(length)/5.0)
        flux = throughput*intrinsic*(1 + 1e-4*self.rng.normal(size=(nFiber, length)))
        flux[3] *= 10                            # an outlier fibre
        norm = throughput*np.ones((1, length))
        variance = np.ones_like(flux)
        flags = MaskHelper(SAT=1)
        spec = PfsMerged(Identity(visit=1), np.arange(nFiber) + 1, wavelength, flux,
                         np.zeros_like(flux, dtype=np.int32), np.zeros_like(flux), norm,
                         np.stack([variance, np.zeros_like(flux), np.zeros_like(flux)], axis=1), flags, {})
        _, combined, _ = combineFibres(spec)
        normBar = np.median(norm)
        self.assertFloatsAlmostEqual(combined, intrinsic*normBar, rtol=2e-4)   # the outlier fibre is clipped

    def testCombineFibresSaturated(self):
        """A saturated fibre is used away from its saturated pixels, but not within saturationMargin"""
        nFiber, length, margin = 10, 100, 3
        wavelength = np.tile(np.linspace(600, 610, length), (nFiber, 1))
        flux = np.full((nFiber, length), 100.0)
        flux[:5] = 200.0                         # bright fibres, saturated at pixel 50 (and spoiled near it)
        flux[:5, 50 - margin:50 + margin + 1] = 1e6
        flux *= 1 + 1e-6*self.rng.normal(size=flux.shape)   # the clipping needs a non-zero spread
        mask = np.zeros_like(flux, dtype=np.int32)
        flags = MaskHelper(SAT=1)
        mask[:5, 50] = flags["SAT"]
        spec = PfsMerged(Identity(visit=1), np.arange(nFiber) + 1, wavelength, flux, mask,
                         np.zeros_like(flux), np.ones_like(flux),
                         np.stack([np.ones_like(flux), np.zeros_like(flux), np.zeros_like(flux)], axis=1),
                         flags, {})
        _, combined, _ = combineFibres(spec, saturationMargin=margin, nClip=1e3)
        self.assertFloatsAlmostEqual(combined[:50 - margin], 150.0, rtol=1e-5)   # all fibres
        self.assertFloatsAlmostEqual(combined[50 - margin:50 + margin + 1], 100.0, rtol=1e-5)  # unsaturated
        self.assertFloatsAlmostEqual(combined[50 + margin + 1:], 150.0, rtol=1e-5)
        _, combined, _ = combineFibres(spec, ignoreSaturatedFibers=True)
        self.assertFloatsAlmostEqual(combined, 100.0, rtol=1e-5)   # the old behaviour: fibres dropped
        # the fraction of fibres masked at each line by combineFibres: saturated, or within the margin
        frac = saturatedFraction(spec, wavelength[0, [10, 50, 50 + margin, 50 + margin + 1]],
                                 saturationMargin=margin)
        self.assertFloatsAlmostEqual(frac, np.array([0.0, 0.5, 0.5, 0.0]), rtol=1e-12)
        self.assertTrue(np.isnan(saturatedFraction(spec, [700.0])[0]))   # off the spectrum
        zeros = np.zeros((0, length))
        empty = PfsMerged(Identity(visit=1), np.zeros(0, dtype=int), zeros, zeros,
                          np.zeros((0, length), dtype=np.int32), zeros, zeros, np.zeros((0, 3, length)),
                          flags, {})
        self.assertTrue(np.all(np.isnan(saturatedFraction(empty, [605.0, 606.0]))))   # no fibres

    def testCombineFibresOneSurvivor(self):
        """A pixel where only one fibre survives the mask keeps that fibre's flux"""
        nFiber, length = 5, 20
        wavelength = np.tile(np.linspace(600, 610, length), (nFiber, 1))
        flux = 100.0 + self.rng.normal(size=(nFiber, length))
        mask = np.zeros_like(flux, dtype=np.int32)
        flags = MaskHelper(BAD=0, SAT=1)
        mask[1:, 7] = flags["BAD"]
        spec = PfsMerged(Identity(visit=1), np.arange(nFiber) + 1, wavelength, flux, mask,
                         np.ones_like(flux), np.ones_like(flux),
                         np.stack([np.ones_like(flux), np.zeros_like(flux), np.zeros_like(flux)], axis=1),
                         flags, {})
        _, combined, _ = combineFibres(spec, saturationMargin=0)
        self.assertFloatsAlmostEqual(combined[7], flux[0, 7], rtol=1e-12)
        self.assertTrue(np.all(np.isfinite(combined)))

    def testUsableFibers(self):
        """Fibres whose status says to ignore their flux, and BAD_PSF, are dropped"""
        statuses = [FiberStatus.GOOD, FiberStatus.BROKENFIBER, FiberStatus.BLOCKED, FiberStatus.BLACKSPOT,
                    FiberStatus.UNILLUMINATED, FiberStatus.BAD_PSF, FiberStatus.GOOD, FiberStatus.BROKENCOBRA]
        config = SimpleNamespace(fiberId=np.arange(1, len(statuses) + 1), fiberStatus=np.array(statuses))
        spec = SimpleNamespace(fiberId=np.array([1, 2, 6, 7, 8]))   # not every fibre has a spectrum
        np.testing.assert_array_equal(usableFibers(spec, config), [1, 7, 8])

    def testUnmarkUnmeasured(self):
        """Previously-measured lines that weren't measured now lose their error and EMPIRICAL_INTENSITY"""
        lines = makeLineList([600.0, 610.0, 620.0, 630.0], intensity=100.0)
        data = lines.data.copy()
        data["intensityErr"] = [1.0, 1.0, 1.0, np.nan]
        data["source"] = [2 | EMPIRICAL, 2 | EMPIRICAL, 2 | EMPIRICAL, 2]
        lines = ReferenceLineSet(data)
        newLines, stale = unmarkUnmeasured(lines, measured=[600.0, 610.0])
        self.assertEqual(list(stale.wavelength.round(3)), [620.0])
        byLam = {round(ll.wavelength, 3): ll for ll in newLines.rows}
        self.assertEqual(byLam[620.0].intensity, 100.0)      # the intensity is kept
        self.assertTrue(np.isnan(byLam[620.0].intensityErr))
        self.assertEqual(byLam[620.0].source, 2)
        self.assertEqual(byLam[600.0].source, 2 | EMPIRICAL)
        self.assertEqual(byLam[600.0].intensityErr, 1.0)
        self.assertEqual(byLam[630.0].source, 2)             # never measured: unchanged
        # lines scaleUnmeasured rewrote have lost EMPIRICAL_INTENSITY, so they are left alone; a line of a
        # scaled species that isn't in the previous list (so wasn't rewritten) is still stale
        lam = [600.0, 610.0, 620.0, 630.0, 640.0]
        data = makeLineList(lam, intensity=100.0).data
        data["intensityErr"] = 0.1
        data["source"] = 2 | EMPIRICAL
        scaled, scales = scaleUnmeasured(ReferenceLineSet(data), makeLineList(lam[:4], intensity=50.0),
                                         measured=lam[:3])
        self.assertFloatsAlmostEqual(scales["NeI"], 2.0, rtol=1e-12)
        newLines, stale = unmarkUnmeasured(scaled, measured=lam[:3])
        self.assertEqual(list(stale.wavelength.round(3)), [640.0])   # 630 was rewritten
        byLam = {round(ll.wavelength, 3): ll for ll in newLines.rows}
        self.assertEqual(byLam[640.0].source, 2)
        self.assertTrue(np.isnan(byLam[640.0].intensityErr))
        self.assertEqual(byLam[630.0].intensity, 100.0)

    def testIntegratedFluxes(self):
        """Bright groups get the integrated flux (split by fitted ratio); faint lines keep the fit"""
        wavelength = np.arange(600.0, 620.0, 0.01)
        continuum = np.full_like(wavelength, 10.0)
        flux = continuum.copy()
        sigma = 0.05
        truth = {605.0: 1000.0, 610.0: 300.0, 610.2: 100.0, 615.0: 2.0}
        for wl, f in truth.items():
            flux += f*np.exp(-0.5*((wavelength - wl)/sigma)**2)/np.sqrt(2*np.pi)/sigma*0.01
        variance = np.full_like(wavelength, 0.01)
        # The fit misses 20% of the flux (a profile mismatch), but gets the blend's ratio right
        result = pd.DataFrame(dict(wavelength=list(truth), description="HeI", fitted=True,
                                   flux=[0.8*f for f in truth.values()], fluxErr=[1.0, 1.0, 1.0, 1.0]))
        res = integratedFluxes(result, wavelength, flux, variance, continuum, minSN=30)
        got = dict(zip(res.wavelength, res.flux))
        self.assertFloatsAlmostEqual(got[605.0], 1000.0, rtol=1e-3)
        self.assertFloatsAlmostEqual(got[610.0], 300.0, rtol=1e-3)
        self.assertFloatsAlmostEqual(got[610.2], 100.0, rtol=1e-3)
        self.assertFloatsAlmostEqual(got[615.0], 0.8*2.0, rtol=1e-9)   # S/N < 30: unchanged
        self.assertEqual(dict(zip(res.wavelength, res.method))[610.0], "integrated, split 2")

    def testScaleUnmeasured(self):
        """Unmeasured lines get the previous intensity times the median measured/previous ratio"""
        lam = [600.0, 610.0, 620.0, 630.0, 640.0]
        previous = makeLineList(lam, intensity=100.0)
        data = previous.data.copy()
        data["intensity"] = [50.0, 50.0, 50.0, 1.0, 1.0]
        data["intensityErr"] = [0.1, 0.1, 0.1, 0.1, 0.1]
        data["source"] = data.source | EMPIRICAL
        lines = ReferenceLineSet(data)
        newLines, scales = scaleUnmeasured(lines, previous, measured=[600.0, 610.0, 620.0])
        self.assertFloatsAlmostEqual(scales["NeI"], 0.5, rtol=1e-12)
        byLam = {round(ll.wavelength, 3): ll for ll in newLines.rows}
        self.assertFloatsAlmostEqual(byLam[630.0].intensity, 50.0, rtol=1e-12)
        self.assertTrue(np.isnan(byLam[630.0].intensityErr))
        self.assertFalse(byLam[630.0].source & EMPIRICAL)
        self.assertTrue(byLam[600.0].source & EMPIRICAL)
        # the ratio's direction: measured/previous (0.5), not previous/measured, which would give 200
        self.assertNotAlmostEqual(byLam[640.0].intensity, 100.0/scales["NeI"])

        # an unmeasured line that isn't in the previous list keeps its intensity (not NaN)
        data = pd.concat([data, data.iloc[[-1]].assign(wavelength=650.0, intensity=7.0)], ignore_index=True)
        newLines, _ = scaleUnmeasured(ReferenceLineSet(data), previous, measured=[600.0, 610.0, 620.0])
        byLam = {round(ll.wavelength, 3): ll for ll in newLines.rows}
        self.assertEqual(byLam[650.0].intensity, 7.0)
        self.assertFloatsAlmostEqual(byLam[640.0].intensity, 50.0, rtol=1e-12)

        # with minPreviousFrac, lines faint in the previous list don't set the scale (e.g. another species'
        # line lies under them)
        lam6 = [600.0, 610.0, 620.0, 630.0, 640.0, 650.0, 660.0]
        prev6 = makeLineList(lam6, intensity=100.0).data
        prev6["intensity"] = [100.0, 100.0, 100.0, 0.1, 0.1, 0.1, 100.0]
        data = prev6.copy()
        data["intensity"] = [50.0, 50.0, 50.0, 1e3, 1e3, 1e3, 1.0]   # ratios 0.5 and 10^4
        data["intensityErr"] = 0.1
        data["source"] = data.source | EMPIRICAL
        measured = lam6[:-1]
        _, scales = scaleUnmeasured(ReferenceLineSet(data), ReferenceLineSet(prev6), measured=measured)
        self.assertFloatsAlmostEqual(scales["NeI"], 0.5*(0.5 + 1e4), rtol=1e-12)   # the default uses all
        newLines, scales = scaleUnmeasured(ReferenceLineSet(data), ReferenceLineSet(prev6), measured=measured,
                                           minPreviousFrac=1e-2)
        self.assertFloatsAlmostEqual(scales["NeI"], 0.5, rtol=1e-12)
        self.assertFloatsAlmostEqual({round(ll.wavelength, 3): ll.intensity for ll in newLines.rows}[660.0],
                                     50.0, rtol=1e-12)

        # a line whose previous intensity is zero doesn't set the scale (its ratio is infinite)
        prevZero = previous.data.copy()
        prevZero["intensity"] = [100.0, 100.0, 100.0, 0.0, 100.0]
        data = lines.data.copy()
        data["intensity"] = [50.0, 60.0, 70.0, 80.0, 1.0]
        _, scales = scaleUnmeasured(ReferenceLineSet(data), ReferenceLineSet(prevZero),
                                    measured=[600.0, 610.0, 620.0, 630.0])
        self.assertFloatsAlmostEqual(scales["NeI"], 0.6, rtol=1e-12)

        # a species with fewer than three bright measured lines isn't scaled
        newLines, scales = scaleUnmeasured(lines, previous, measured=[600.0, 610.0])
        self.assertEqual(scales, {})
        self.assertEqual({round(ll.wavelength, 3): ll.intensity for ll in newLines.rows}[630.0], 1.0)

    def testMergedExpTime(self):
        """The exposure time is the mean of the pfsArms', not the sum (PIPE2D-1957)"""
        with lsst.utils.tests.temporaryDirectory() as tempDir:
            paths = [f"{tempDir}/pfsArm-{ii}.fits" for ii in range(3)]
            for path, expTime in zip(paths, (30.0, 30.0, 33.0)):
                writeArmConfig(path, expTime)
            self.assertFloatsAlmostEqual(mergedExpTime(FakeArmButler(paths), 1), 31.0, rtol=1e-12)

            writeArmConfig(f"{tempDir}/zero.fits", 0.0)
            with self.assertRaises(RuntimeError):
                mergedExpTime(FakeArmButler([f"{tempDir}/zero.fits"]), 1)
        with self.assertRaises(RuntimeError):
            mergedExpTime(FakeArmButler([]), 1)

    def testPerSecond(self):
        """Fluxes and errors are divided by the exposure time, once; the input is unchanged"""
        result = pd.DataFrame(dict(wavelength=[600.0, 610.0], flux=[600.0, -30.0], fluxErr=[6.0, 3.0],
                                   fitted=[True, True]))
        rates = perSecond(result, 30.0)
        self.assertFloatsAlmostEqual(rates.flux.to_numpy(), [20.0, -1.0], rtol=1e-12)
        self.assertFloatsAlmostEqual(rates.fluxErr.to_numpy(), [0.2, 0.1], rtol=1e-12)
        self.assertFloatsAlmostEqual(result.flux.to_numpy(), [600.0, -30.0], rtol=0)
        np.testing.assert_array_equal(rates.wavelength, result.wavelength)
        for expTime in (0.0, -1.0, np.nan):
            with self.assertRaises(ValueError):
                perSecond(result, expTime)


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    runTests(globals())
