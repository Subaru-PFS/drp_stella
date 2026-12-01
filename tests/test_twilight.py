import os
import tempfile

import astropy.io.fits
import numpy as np

import lsst.utils.tests

from pfs.datamodel import Identity, MaskHelper, Target, TargetType
from pfs.datamodel.pfsSimpleSpectrum import PfsSimpleSpectrum
from pfs.drp.stella.datamodel import PfsArm
from pfs.drp.stella.lsf import GaussianLsf, LsfDict
from pfs.drp.stella.synthetic import SyntheticConfig, makeSyntheticDetectorMap, makeSyntheticPfsConfig
from pfs.drp.stella.tests import runTests
from pfs.drp.stella.twilight import MeasureTwilightOffsetsConfig, measureTwilightOffsets

display = None


def makeAbsorptionFlux(wavelength, centers, depth, sigma):
    """Continuum of unity with narrow Gaussian absorption dips

    Parameters
    ----------
    wavelength : `numpy.ndarray` of `float`
        Wavelength array (nm).
    centers : iterable of `float`
        Central wavelengths of the absorption lines (nm).
    depth : `float`
        Depth of each absorption line, as a fraction of the continuum.
    sigma : `float`
        Width of each absorption line (nm).

    Returns
    -------
    flux : `numpy.ndarray` of `float`
        Flux array, with the same shape as ``wavelength``.
    """
    flux = np.ones_like(wavelength)
    for center in centers:
        flux *= 1.0 - depth * np.exp(-0.5 * ((wavelength - center) / sigma) ** 2)
    return flux


def makeEmissionFlux(wavelength, centers, depth, sigma):
    """Continuum of unity with narrow Gaussian emission bumps

    Parameters
    ----------
    wavelength : `numpy.ndarray` of `float`
        Wavelength array (nm).
    centers : iterable of `float`
        Central wavelengths of the emission lines (nm).
    depth : `float`
        Height of each emission line, as a fraction of the continuum.
    sigma : `float`
        Width of each emission line (nm).

    Returns
    -------
    flux : `numpy.ndarray` of `float`
        Flux array, with the same shape as ``wavelength``.
    """
    flux = np.ones_like(wavelength)
    for center in centers:
        flux += depth * np.exp(-0.5 * ((wavelength - center) / sigma) ** 2)
    return flux


class MeasureTwilightOffsetsTestCase(lsst.utils.tests.TestCase):
    """Test that `measureTwilightOffsets` recovers injected wavelength shifts"""

    def setUp(self):
        self.rng = np.random.RandomState(12345)

        lineSigma = 4.321  # nm
        density = 0.5  # Average number of lines per lineSigma
        depth = 0.4  # Maximum depth of the absorption lines (fraction of continuum)
        minWavelength = 400.0  # nm
        maxWavelength = 600.0  # nm
        buffer = 10.0  # nm
        templateResolution = 0.01  # nm

        self.synthConfig = SyntheticConfig()
        self.synthConfig.height = 512  # Fewer rows than the default: keeps the test fast
        self.pfsDesignId = 0x1234
        self.visit = 98765
        self.arm = "r"
        self.spectrograph = 1

        self.pfsConfig = makeSyntheticPfsConfig(
            self.synthConfig, self.pfsDesignId, self.visit, rng=self.rng, fracSky=0.5, fracFluxStd=0.0
        )
        self.detectorMap = makeSyntheticDetectorMap(
            self.synthConfig, minWl=minWavelength, maxWl=maxWavelength
        )
        # Dispersion is about 0.39 nm/pixel

        self.centers = [450.0, 500.0, 550.0]
        self.halfWidth = 25.0
        self.shiftsMinMax = 0.321  # nm

        self.config = MeasureTwilightOffsetsConfig()
        self.config.wavelength = self.centers
        self.config.halfWidth = [self.halfWidth] * len(self.centers)
        self.config.maxOffset = 0.7
        self.config.priorOffset = 0.5

        # Ensure mask names are set up
        maskFlags = MaskHelper()
        for name in set(self.config.mask) | set(self.config.solarMask) | set(self.config.skyMask):
            maskFlags.add(name)

        self.skyFiberId = self.pfsConfig.fiberId[self.pfsConfig.targetType == int(TargetType.SKY)]
        self.assertGreater(len(self.skyFiberId), 1)

        # A finely-sampled template with absorption dips at the line centers, well outside the
        # range we'll fit so the shifted template never runs off the end during interpolation.
        templateWavelength = np.arange(minWavelength - buffer, maxWavelength + buffer, templateResolution)
        numLines = (maxWavelength - minWavelength) / lineSigma * density
        centers = self.rng.uniform(minWavelength - buffer, maxWavelength + buffer, size=int(numLines))
        # Saved for reuse by tests (e.g. testAtmosphere) that need to synthesize an observed
        # spectrum whose solar-absorption component actually matches this template's lines --
        # as opposed to self.centers, which is the (unrelated) list of fitting-window centers.
        self.templateCenters = centers
        self.templateDepth = depth
        self.templateLineSigma = lineSigma
        templateFlux = makeAbsorptionFlux(templateWavelength, centers, depth, lineSigma)
        templateMask = np.zeros(templateWavelength.shape, dtype=np.int32)
        template = PfsSimpleSpectrum(
            Target(0, 0, "0,0", 0, ra=0.0, dec=0.0),
            templateWavelength,
            templateFlux,
            templateMask,
            maskFlags,
        )
        templateDir = tempfile.mkdtemp()
        self.templatePath = os.path.join(templateDir, "solar_spectrum.fits")
        template.writeFits(self.templatePath)
        self.addCleanup(os.remove, self.templatePath)
        self.config.solarTemplate = self.templatePath

        # A sky template with narrow emission bumps (unlike the target template's absorption dips,
        # so the two templates' flux-ratio bases aren't degenerate/collinear). This test doesn't
        # inject any sky emission lines into the observed spectrum, so the sky component should
        # just fit to ~zero amplitude and not affect the recovered offset.
        skyLineSigma = 1.234  # nm: narrower than the target's lines, so the shapes are distinct
        skyDepth = 0.4
        skyCenters = self.rng.uniform(minWavelength - buffer, maxWavelength + buffer, size=int(numLines))
        skyTemplateFlux = makeEmissionFlux(templateWavelength, skyCenters, skyDepth, skyLineSigma)
        skyMask = np.zeros(templateWavelength.shape, dtype=np.int32)
        skyTemplate = PfsSimpleSpectrum(
            Target(0, 0, "0,0", 0, ra=0.0, dec=0.0),
            templateWavelength,
            skyTemplateFlux,
            skyMask,
            maskFlags,
        )
        self.skyTemplatePath = os.path.join(templateDir, "sky_spectrum.fits")
        skyTemplate.writeFits(self.skyTemplatePath)
        self.addCleanup(os.remove, self.skyTemplatePath)
        self.config.skyTemplate = self.skyTemplatePath

        # A distinct injected wavelength shift for each sky fiber (nm).
        self.shifts = dict(
            zip(self.skyFiberId, np.linspace(-self.shiftsMinMax, self.shiftsMinMax, len(self.skyFiberId)))
        )

        numFibers = len(self.pfsConfig)
        length = self.synthConfig.height
        identity = Identity(self.visit, self.arm, self.spectrograph, self.pfsDesignId)
        wavelength = np.vstack([self.detectorMap.getWavelength(ff) for ff in self.pfsConfig.fiberId])
        variance = np.full((numFibers, length), 1.0e-4, dtype=np.float32)
        flux = np.empty((numFibers, length), dtype=np.float32)
        for ii, ff in enumerate(self.pfsConfig.fiberId):
            wl = wavelength[ii]
            shift = self.shifts.get(ff, 0.0)
            spectrumFlux = makeAbsorptionFlux(wl - shift, centers, depth, lineSigma)

            # Perturb the continuum with a smooth polynomial (e.g., as from imperfect flux calibration).
            # Keep the perturbation modest so the continuum stays well clear of zero everywhere in the
            # fitting range: a large coefficient on the quadratic term can otherwise drive chebval to
            # ~zero (or negative) in the middle of the range, destroying the SNR of the affected windows.
            norm = 2 * (wl - wl.min()) / (wl.max() - wl.min()) - 1
            coeff = np.array([1.0, 0.0, 0.0]) + self.rng.uniform(-0.1, 0.1, size=3)
            spectrumFlux = spectrumFlux * np.polynomial.chebyshev.chebval(norm, coeff)

            spectrumFlux += self.rng.normal(0.0, np.sqrt(variance[ii]), size=length)
            flux[ii] = spectrumFlux

        mask = np.zeros((numFibers, length), dtype=np.int32)
        sky = np.zeros((numFibers, length), dtype=np.float32)
        norm = np.ones((numFibers, length), dtype=np.float32)
        covar = np.zeros((numFibers, 3, length), dtype=np.float32)
        covar[:, 0, :] = variance

        self.pfsArm = PfsArm(
            identity, self.pfsConfig.fiberId, wavelength, flux, mask, sky, norm, covar, maskFlags, {}
        )

        # An LSF so narrow (in detector pixels) that warping it onto the template's much finer
        # native wavelength grid still yields (to within floating-point precision) an identity
        # convolution kernel: the runtime LSF-convolution of the (now raw) target template should
        # not perturb this test's recovered offsets relative to the pre-runtime-convolution behaviour.
        self.lsf = LsfDict(
            {ff: GaussianLsf(self.synthConfig.height, 1.0e-6) for ff in self.pfsConfig.fiberId}
        )

    def assertShiftsRecovered(self, results, numSigma=3.0):
        """Check that the injected shifts are recovered

        Parameters
        ----------
        results : `lsst.pipe.base.Struct`
            Results from `measureTwilightOffsets`.
        numSigma : `float`
            Tolerance, in units of the offset uncertainty.
        """
        np.testing.assert_array_equal(results.wavelength, self.centers)
        for ii, ff in enumerate(results.fiberId):
            offset = results.offset[ii]
            offsetErr = results.offsetErr[ii]
            self.assertTrue(np.all(np.isfinite(offset)), msg=f"fiberId={ff}")
            self.assertTrue(np.all(np.isfinite(offsetErr)), msg=f"fiberId={ff}")
            diff = np.abs(offset - self.shifts[ff])
            self.assertTrue(
                np.all(diff <= numSigma * offsetErr),
                msg=f"fiberId={ff}: diff={diff}, offsetErr={offsetErr}",
            )

    def testRecoverShifts(self):
        """Check that the injected shifts are recovered"""
        results = measureTwilightOffsets(self.pfsArm, self.config, fiberId=self.skyFiberId, lsf=self.lsf)
        np.testing.assert_array_equal(results.fiberId, sorted(self.skyFiberId))
        self.assertEqual(results.offset.shape, (len(self.skyFiberId), len(self.centers)))
        self.assertShiftsRecovered(results)

    def testDefaultLsf(self):
        """Check that the default (Gaussian) LSF works

        The arm's default LSF width is much smaller than the width of the
        lines in the synthetic spectra, so it shouldn't affect the results.
        """
        results = measureTwilightOffsets(self.pfsArm, self.config, fiberId=self.skyFiberId)
        self.assertShiftsRecovered(results)

    def testOffsetBeyondRange(self):
        """Offsets beyond the search range have no uncertainty"""
        maxOffset = 0.15
        self.config.maxOffset = maxOffset
        results = measureTwilightOffsets(self.pfsArm, self.config, fiberId=self.skyFiberId, lsf=self.lsf)
        for ii, ff in enumerate(results.fiberId):
            shift = abs(self.shifts[ff])
            if shift > 1.5 * maxOffset:
                self.assertTrue(np.all(np.isnan(results.offsetErr[ii])), msg=f"fiberId={ff}, shift={shift}")
            elif shift < 0.5 * maxOffset:
                self.assertTrue(
                    np.all(np.isfinite(results.offsetErr[ii])), msg=f"fiberId={ff}, shift={shift}"
                )

    def testWindows(self):
        """Windows beyond the wavelength range are dropped"""
        self.config.wavelength = [300.0] + self.centers + [595.0]
        self.config.halfWidth = [10.0] + [self.halfWidth] * len(self.centers) + [10.0]
        fiberId = self.skyFiberId[:2]
        results = measureTwilightOffsets(self.pfsArm, self.config, fiberId=fiberId, lsf=self.lsf)
        np.testing.assert_array_equal(results.wavelength, self.centers)
        self.assertEqual(results.offset.shape, (len(fiberId), len(self.centers)))

    def testValidate(self):
        """Mismatched wavelength and halfWidth lengths raise"""
        self.config.halfWidth = [self.halfWidth]
        with self.assertRaises(ValueError):
            measureTwilightOffsets(self.pfsArm, self.config, fiberId=self.skyFiberId, lsf=self.lsf)

    def testMissingFiber(self):
        """Requesting a fiber that isn't in the spectra raises"""
        with self.assertRaises(RuntimeError):
            measureTwilightOffsets(self.pfsArm, self.config, fiberId=[12345], lsf=self.lsf)

    def testAtmosphere(self):
        """Check that the shifts are recovered with atmospheric absorption"""
        featureCenter = 500.0  # nm: within the halfWidth=25nm window centered there
        featureSigma = 3.0  # nm
        maxDepth = 0.5  # depth of the absorption feature at pwvGridMax
        pwvGridMax = 20.0  # mm
        pwv = 8.0  # mm

        transmissionWavelength = np.arange(390.0, 610.0, 0.05)

        def makeTransmission(pwv):
            depth = maxDepth * pwv / pwvGridMax
            return 1.0 - depth * np.exp(-0.5 * ((transmissionWavelength - featureCenter) / featureSigma) ** 2)

        zdList = []
        pwvList = []
        transmissionList = []
        for zd in (0.0, 90.0):
            for gridPwv in (0.0, 5.0, 10.0, 15.0, 20.0):
                zdList.append(zd)
                pwvList.append(gridPwv)
                transmissionList.append(makeTransmission(gridPwv))

        atmosphereDir = tempfile.mkdtemp()
        atmospherePath = os.path.join(atmosphereDir, "pfs_atmosphere.fits")
        waveHdu = astropy.io.fits.ImageHDU(transmissionWavelength.astype(np.float64), name="WAVELENGTH")
        columns = [
            astropy.io.fits.Column(name="zd", format="D", array=np.array(zdList, dtype=float)),
            astropy.io.fits.Column(name="pwv", format="D", array=np.array(pwvList, dtype=float)),
            astropy.io.fits.Column(
                name="transmission",
                format=f"{transmissionWavelength.size}D",
                array=np.array(transmissionList, dtype=float),
            ),
        ]
        transHdu = astropy.io.fits.BinTableHDU.from_columns(columns, name="TRANSMISSION")
        hduList = astropy.io.fits.HDUList([astropy.io.fits.PrimaryHDU(), waveHdu, transHdu])
        hduList.writeto(atmospherePath, overwrite=True)
        self.addCleanup(os.remove, atmospherePath)

        transmission = makeTransmission(pwv)
        numFibers = len(self.pfsConfig)
        length = self.synthConfig.height
        flux = np.empty((numFibers, length), dtype=np.float32)
        wavelength = self.pfsArm.wavelength
        for ii, ff in enumerate(self.pfsConfig.fiberId):
            wl = wavelength[ii]
            shift = self.shifts.get(ff, 0.0)
            # Use the same line centers/depth/sigma that built the solar template file
            # (self.centers is instead the unrelated list of fitting-window centers).
            spectrumFlux = makeAbsorptionFlux(
                wl - shift, self.templateCenters, self.templateDepth, self.templateLineSigma
            )
            spectrumFlux *= np.interp(wl, transmissionWavelength, transmission)

            norm = 2 * (wl - wl.min()) / (wl.max() - wl.min()) - 1
            coeff = np.array([1.0, 0.0, 0.0]) + self.rng.uniform(-0.1, 0.1, size=3)
            spectrumFlux = spectrumFlux * np.polynomial.chebyshev.chebval(norm, coeff)

            variance = self.pfsArm.covar[ii, 0, :]
            spectrumFlux += self.rng.normal(0.0, np.sqrt(variance), size=length)
            flux[ii] = spectrumFlux

        pfsArm = PfsArm(
            self.pfsArm.identity,
            self.pfsConfig.fiberId,
            wavelength,
            flux,
            self.pfsArm.mask,
            self.pfsArm.sky,
            self.pfsArm.norm,
            self.pfsArm.covar,
            self.pfsArm.flags,
            {},
        )

        self.config.pwv = pwv
        self.config.atmosphere = atmospherePath
        results = measureTwilightOffsets(
            pfsArm,
            self.config,
            fiberId=self.skyFiberId,
            lsf=self.lsf,
            zenithDistance=0.0,  # Exactly matches a grid point
        )
        self.assertShiftsRecovered(results, 5.0)


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    runTests(globals())
