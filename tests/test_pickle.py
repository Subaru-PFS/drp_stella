"""Tests of pickling of the classes that carry data products

Every python type for a butler storage class (as defined in the obs_pfs
package's ``butler.yaml``) provided by drp_stella should have its pickling
tested, whether here or elsewhere; ``testCoverage`` checks this.
"""

import importlib
import os

import astropy.io.fits
import numpy as np
import yaml

import lsst.afw.coord
import lsst.afw.image
import lsst.daf.base
import lsst.geom
import lsst.utils
import lsst.utils.tests

from pfs.datamodel import CalibIdentity, Identity, MaskHelper, Observations, Target, TargetType
from pfs.datamodel.h4Persistence1D import SpatialProfile, TrapComponent
from pfs.datamodel.pfsFocalPlaneFunction import PfsOversampledSpline
from pfs.datamodel.tests import assertObjectsEqual, assertPickleRoundTrip
from pfs.drp.stella import DetectorMap, FiberProfile, FiberProfileSet, FiberTraceSet
from pfs.drp.stella.FiberKernelContinued import FiberKernel
from pfs.drp.stella.arcLine import ArcLineSet
from pfs.drp.stella.datamodel import PfsArm, PfsConfig, PfsFiberNorms, PfsMerged, PfsObject, PfsReference
from pfs.drp.stella.datamodel import PfsSingle
from pfs.drp.stella.datamodel.h4Persistence1D import H4Persistence1DBasicModel
from pfs.drp.stella.datamodel.pfsTargetSpectra import PfsCalibratedSpectra, PfsObjectSpectra
from pfs.drp.stella.focalPlaneFunction import (
    BlockedOversampledSpline,
    ConstantFocalPlaneFunction,
    ConstantPerFiber,
    FiberPolynomials,
    FluxCalib,
    FocalPlaneFunction,
    FocalPlanePolynomial,
    OversampledSpline,
    PolynomialPerFiber,
)
from pfs.drp.stella.lsf import FixedEmpiricalLsf, GaussianKernel1D, GaussianLsf, Lsf, LsfDict
from pfs.drp.stella.lsfLine import LsfLineSet
from pfs.drp.stella.pickleUtils import pickleVisitInfo
from pfs.drp.stella.referenceLine import ReferenceLineSet
from pfs.drp.stella.subtractSky2d import SkyModel
from pfs.drp.stella.synthetic import SyntheticConfig, makeSyntheticDetectorMap, makeSyntheticPfsConfig
from pfs.drp.stella.tests.utils import runTests
from pfs.drp.stella.utils.psf import fwhmToSigma

display = None

# Where the pickling of each python type for a butler storage class is tested
PICKLE_TESTS = {
    "pfs.drp.stella.DetectorMap": "testDetectorMap; and test_*DetectorMap.py for the subclasses",
    "pfs.drp.stella.FiberProfileSet": "testFiberProfileSet",
    "pfs.drp.stella.FiberTraceSet": "testFiberTraceSet; and test_FiberTraceSet.py",
    "pfs.drp.stella.arcLine.ArcLineSet": "testArcLineSet",
    "pfs.drp.stella.armLsf.ArmLsf": "test_armLsf.py",
    "pfs.drp.stella.datamodel.h4Persistence1D.H4Persistence1DBasicModel": "testH4Persistence1D",
    "pfs.drp.stella.datamodel.PfsArm": "testFiberArraySets",
    "pfs.drp.stella.datamodel.PfsConfig": "testPfsConfig",
    "pfs.drp.stella.datamodel.PfsFiberNorms": "testPfsFiberNorms",
    "pfs.drp.stella.datamodel.PfsMerged": "testFiberArraySets",
    "pfs.drp.stella.datamodel.PfsObject": "testFiberArrays",
    "pfs.drp.stella.datamodel.PfsSingle": "testFiberArrays",
    "pfs.drp.stella.datamodel.pfsTargetSpectra.PfsCalibratedSpectra": "testTargetSpectra",
    "pfs.drp.stella.datamodel.pfsTargetSpectra.PfsObjectSpectra": "testTargetSpectra",
    "pfs.drp.stella.focalPlaneFunction.FocalPlaneFunction": "testFocalPlaneFunctions",
    "pfs.drp.stella.lsf.Lsf": "testLsf; and test_lsf.py",
    "pfs.drp.stella.lsf.LsfDict": "testLsf",
    "pfs.drp.stella.lsfLine.LsfLineSet": "testLsfLineSet",
    "pfs.drp.stella.lsfModel.ArmLsfModel": "test_armLsf.py (an alias for ArmLsf)",
    "pfs.drp.stella.spectraLsf.SpectraLsf": "test_spectraLsf.py",
    "pfs.drp.stella.subtractSky2d.SkyModel": "testSkyModel",
}


class PickleTestCase(lsst.utils.tests.TestCase):
    """Test that the classes that carry data products can be pickled"""

    def setUp(self):
        self.rng = np.random.default_rng(12345)
        self.synthConfig = SyntheticConfig()
        self.synthConfig.height = 200
        self.synthConfig.width = 300
        self.synthConfig.separation = 21.0
        self.numFibers = self.synthConfig.numFibers
        self.fiberId = self.synthConfig.fiberId
        self.length = 100
        self.identity = Identity(visit=12345, arm="r", spectrograph=1, pfsDesignId=0x1234)
        self.calibIdentity = CalibIdentity(obsDate="2026-12-07", spectrograph=1, arm="r", visit0=12345)
        self.metadata = {"KEY": "VALUE", "NUMBER": 12345}

    def checkPickle(self, obj, compare=None):
        """Check that pickling works

        Parameters
        ----------
        obj : `object`
            Object to pickle.
        compare : callable, optional
            Function to compare the original and copy. If not provided, we
            compare all attributes.

        Returns
        -------
        copy : `object`
            Unpickled copy of the object.
        """
        return assertPickleRoundTrip(self, obj, compare)

    def testH4Persistence1D(self):
        components = [
            TrapComponent(fraction=0.6, tau=0.7, fMid=0.8, fractionErr=0.9),
            TrapComponent(fraction=0.2, tau=0.3, fMid=0.4, fractionErr=0.5),
        ]
        profile = self.rng.uniform(size=(len(self.fiberId), 100, len(components)))
        spatialProfile = SpatialProfile(self.fiberId, profile)
        model = H4Persistence1DBasicModel(components, spatialProfile, name="test")
        self.checkPickle(model)

    def makeFiberArraySet(self, cls):
        """Make a PfsFiberArraySet subclass with random values"""
        shape = (self.numFibers, self.length)
        flags = MaskHelper(BAD=0, SAT=1)
        return cls(
            self.identity,
            self.fiberId,
            np.tile(np.linspace(600, 900, self.length), (self.numFibers, 1)),
            self.rng.normal(size=shape).astype(np.float32),
            self.rng.choice([0, 1, 2], size=shape).astype(np.int32),
            self.rng.normal(size=shape).astype(np.float32),
            self.rng.uniform(size=shape).astype(np.float32),
            self.rng.uniform(size=(self.numFibers, 3, self.length)).astype(np.float32),
            flags,
            self.metadata,
        )

    def testFiberArraySets(self):
        """Test pickling of PfsArm and PfsMerged"""
        for cls in (PfsArm, PfsMerged):
            with self.subTest(cls=cls.__name__):
                spectra = self.makeFiberArraySet(cls)
                copy = self.checkPickle(spectra)
                self.assertEqual(len(copy), self.numFibers)
                np.testing.assert_array_equal(copy.select(fiberId=self.fiberId[1]).flux, spectra.flux[1:2])

                spectra.lsf = LsfDict({int(ff): GaussianLsf(self.length, 1.2) for ff in self.fiberId})
                copy = self.checkPickle(spectra)

    def makeFiberArray(self, cls, objId: int = 1):
        """Make a PfsFiberArray subclass with random values"""
        num = 2
        target = Target(1, 2, "3,4", objId, 123.45, -12.34, TargetType.SCIENCE, {"g": 1.0})
        observations = Observations(
            np.arange(num, dtype=int) + 12345,
            ["r"] * num,
            np.ones(num, dtype=int),
            np.full(num, 0x1234, dtype=int),
            np.full(num, 3, dtype=int),
            self.rng.uniform(size=(num, 2)),
            self.rng.uniform(size=(num, 2)),
        )
        return cls(
            target,
            observations,
            np.linspace(600, 900, self.length),
            self.rng.normal(size=self.length),
            self.rng.choice([0, 1, 2], size=self.length).astype(np.int32),
            self.rng.normal(size=self.length),
            self.rng.uniform(size=(3, self.length)),
            self.rng.uniform(size=(2, 2)),
            MaskHelper(BAD=0, SAT=1),
            self.metadata,
        )

    def testFiberArrays(self):
        """Test pickling of single spectra"""
        for cls in (PfsSingle, PfsObject):
            with self.subTest(cls=cls.__name__):
                spectrum = self.makeFiberArray(cls)
                copy = self.checkPickle(spectrum)
                self.assertEqual(copy.target, spectrum.target)

        reference = PfsReference(
            Target(1, 2, "3,4", 5),
            np.linspace(600, 900, self.length),
            self.rng.normal(size=self.length),
            np.zeros(self.length, dtype=np.int32),
            MaskHelper(BAD=0),
            self.metadata,
        )
        self.checkPickle(reference)

    def testTargetSpectra(self):
        """Test pickling of PfsCalibratedSpectra and PfsObjectSpectra"""
        for cls, spectrumCls in ((PfsCalibratedSpectra, PfsSingle), (PfsObjectSpectra, PfsObject)):
            with self.subTest(cls=cls.__name__):
                spectra = cls(
                    [self.makeFiberArray(spectrumCls, objId) for objId in range(1, 4)], self.metadata
                )
                copy = self.checkPickle(spectra)
                self.assertEqual(copy[2].target.objId, 2)  # Lookup works

    def testPfsConfig(self):
        """Test pickling of PfsConfig"""
        damdConfig = makeSyntheticPfsConfig(self.synthConfig, 0x1234, 12345, rng=np.random.RandomState(12345))
        kwargs = {name: getattr(damdConfig, name) for name in damdConfig._scalars + damdConfig._keywords}
        pfsConfig = PfsConfig(fiberStatus=damdConfig.fiberStatus, **kwargs)
        copy = self.checkPickle(pfsConfig)
        np.testing.assert_array_equal(copy.select(fiberId=self.fiberId[1]).fiberId, [self.fiberId[1]])

    def testPfsFiberNorms(self):
        """Test pickling of PfsFiberNorms"""
        fiberNorms = PfsFiberNorms(
            self.calibIdentity,
            self.fiberId,
            self.rng.uniform(size=(self.numFibers, self.length)),
            self.rng.uniform(1, 2, size=(self.numFibers, self.length)),
            {1: 0x12345678},
            astropy.io.fits.ImageHDU(self.rng.uniform(size=123)),
            self.metadata,
        )
        copy = self.checkPickle(fiberNorms)
        self.assertEqual(copy.hash, fiberNorms.hash)

    def makeVisitInfo(self) -> lsst.afw.image.VisitInfo:
        """Make a VisitInfo with all values set"""
        DateTime = lsst.daf.base.DateTime
        return lsst.afw.image.VisitInfo(
            exposureTime=30.0,
            darkTime=31.0,
            date=DateTime(60000.123456789, DateTime.MJD, DateTime.TAI),
            ut1=12345.6,
            era=1.2 * lsst.geom.radians,
            boresightRaDec=lsst.geom.SpherePoint(1.0, 0.5, lsst.geom.radians),
            boresightAzAlt=lsst.geom.SpherePoint(2.0, 1.0, lsst.geom.radians),
            boresightAirmass=1.1,
            boresightRotAngle=0.3 * lsst.geom.radians,
            rotType=lsst.afw.image.RotType.SKY,
            observatory=lsst.afw.coord.Observatory(1.0 * lsst.geom.degrees, 2.0 * lsst.geom.degrees, 4139.0),
            weather=lsst.afw.coord.Weather(1.0, 600.0, 20.0),
            instrumentLabel="PFS",
            id=12345,
            focusZ=0.1,
            observationType="arc",
            scienceProgram="program",
            observationReason="testing",
            object="lamp",
            hasSimulatedContent=True,
        )

    def testVisitInfo(self):
        """Test pickling of VisitInfo, which is part of some data products"""
        for visitInfo in (self.makeVisitInfo(), lsst.afw.image.VisitInfo()):
            copy = self.checkPickle(visitInfo)
            self.assertEqual(copy, visitInfo)

    def makeFiberProfiles(self) -> FiberProfileSet:
        """Make a FiberProfileSet with Gaussian profiles"""
        sigma = fwhmToSigma(self.synthConfig.fwhm)
        metadata = lsst.daf.base.PropertyList()
        metadata.set("KEY", "VALUE")
        profiles = FiberProfileSet.makeEmpty(self.calibIdentity, self.makeVisitInfo(), metadata)
        for fiberId in self.fiberId:
            profiles[fiberId] = FiberProfile.makeGaussian(sigma, self.synthConfig.height, 5, 3)
        return profiles

    def testFiberProfileSet(self):
        """Test pickling of FiberProfileSet"""
        profiles = self.makeFiberProfiles()
        copy = self.checkPickle(profiles)
        self.assertEqual(copy.getVisitInfo(), profiles.getVisitInfo())

    def assertFiberTraceSetEqual(self, left: FiberTraceSet, right: FiberTraceSet):
        """Assert that two FiberTraceSets are equal"""
        self.assertEqual(len(left), len(right))
        for ll, rr in zip(left, right):
            self.assertEqual(ll.fiberId, rr.fiberId)
            self.assertEqual(ll.trace.getBBox(), rr.trace.getBBox())
            self.assertFloatsEqual(ll.trace.image.array, rr.trace.image.array)
            self.assertFloatsEqual(ll.trace.mask.array, rr.trace.mask.array)
            self.assertFloatsEqual(ll.trace.variance.array, rr.trace.variance.array)
        assertObjectsEqual(self, left.metadata.toDict(), right.metadata.toDict())

    def testFiberTraceSet(self):
        """Test pickling of FiberTraceSet"""
        traces = self.makeFiberProfiles().makeFiberTracesFromDetectorMap(
            makeSyntheticDetectorMap(self.synthConfig)
        )
        self.checkPickle(traces, self.assertFiberTraceSetEqual)

    def assertDetectorMapEqual(self, left: DetectorMap, right: DetectorMap):
        """Assert that two DetectorMaps are equal"""
        self.assertEqual(left.getBBox(), right.getBBox())
        self.assertFloatsEqual(left.getFiberId(), right.getFiberId())
        for fiberId in left.getFiberId():
            self.assertFloatsEqual(left.getXCenter(fiberId), right.getXCenter(fiberId))
            self.assertFloatsEqual(left.getWavelength(fiberId), right.getWavelength(fiberId))
        # Pickling goes through FITS, which adds some header keywords, and
        # sets OBSTYPE (the VisitInfo's observationType) to "detectorMap"
        for key, value in left.metadata.toDict().items():
            self.assertEqual(right.metadata.get(key), value, msg=key)
        leftVisitInfo = pickleVisitInfo(left.visitInfo)[1][0]
        rightVisitInfo = pickleVisitInfo(right.visitInfo)[1][0]
        del leftVisitInfo["observationType"]
        del rightVisitInfo["observationType"]
        self.assertEqual(leftVisitInfo, rightVisitInfo)

    def testDetectorMap(self):
        """Test pickling of DetectorMap

        Pickling of the different DetectorMap subclasses is tested more
        thoroughly in the tests specific to those subclasses.
        """
        detMap = makeSyntheticDetectorMap(self.synthConfig)
        detMap.setVisitInfo(self.makeVisitInfo())
        detMap.metadata.set("KEY", "VALUE")
        self.checkPickle(detMap, self.assertDetectorMapEqual)

    def testFiberKernel(self):
        """Test pickling of FiberKernel"""
        halfWidth = 3
        xNumBlocks = 2
        yNumBlocks = 4
        values = self.rng.uniform(size=2 * halfWidth * xNumBlocks * yNumBlocks)
        kernel = FiberKernel(lsst.geom.Extent2I(4096, 4176), halfWidth, xNumBlocks, yNumBlocks, values)

        def compare(left: FiberKernel, right: FiberKernel):
            self.assertEqual(left.dims, right.dims)
            self.assertEqual(left.halfWidth, right.halfWidth)
            self.assertEqual(left.xNumBlocks, right.xNumBlocks)
            self.assertEqual(left.yNumBlocks, right.yNumBlocks)
            self.assertFloatsEqual(left.values, right.values)

        self.checkPickle(kernel, compare)

    def testFocalPlaneFunctions(self):
        """Test pickling of the various FocalPlaneFunction classes"""
        rr = self.rng.uniform
        wavelength = np.linspace(600, 900, self.length)
        constant = ConstantFocalPlaneFunction(
            wavelength, rr(size=self.length), rr(size=self.length) > 0.9, rr(size=self.length)
        )
        knots = np.concatenate(([600.0] * 3, np.linspace(600, 900, 20), [900.0] * 3))
        splineArgs = (knots, rr(size=knots.size - 4), 3, wavelength, rr(size=self.length), 0.0)
        positions = rr(-200, 200, size=(self.numFibers, 2))
        functions = [
            constant,
            OversampledSpline(*splineArgs),
            BlockedOversampledSpline({float(ff): PfsOversampledSpline(*splineArgs) for ff in self.fiberId}),
            PolynomialPerFiber(
                {int(ff): rr(size=3) for ff in self.fiberId},
                {int(ff): float(rr()) for ff in self.fiberId},
                600.0,
                900.0,
            ),
            FluxCalib(
                rr(size=4), np.array([600.0, -1.0, -1.0]), np.array([900.0, 1.0, 1.0]), constant.asDatamodel()
            ),
            FocalPlanePolynomial(rr(size=6), 200.0, 0.01),
            ConstantPerFiber(self.fiberId, rr(size=self.numFibers), rr(size=self.numFibers)),
            FiberPolynomials(
                self.fiberId,
                [rr(size=6) for _ in self.fiberId],
                positions[:, 0],
                positions[:, 1],
                10.0,
                rr(size=self.numFibers),
            ),
        ]
        evalWavelength = np.tile(np.linspace(650, 850, 10), (self.numFibers, 1))
        for func in functions:
            with self.subTest(function=type(func).__name__):

                def compare(left: FocalPlaneFunction, right: FocalPlaneFunction):
                    assertObjectsEqual(self, left.asDatamodel(), right.asDatamodel())
                    # FiberPolynomials doesn't depend on wavelength, so it only supports one per fiber
                    wavelength = (
                        evalWavelength[:, 0] if isinstance(left, FiberPolynomials) else evalWavelength
                    )
                    leftEval = left.evaluate(wavelength, self.fiberId, positions)
                    rightEval = right.evaluate(wavelength, self.fiberId, positions)
                    for name in ("values", "masks", "variances"):
                        leftValue = getattr(leftEval, name)
                        np.testing.assert_array_equal(leftValue, getattr(rightEval, name), err_msg=name)
                        if name == "values":
                            self.assertTrue(np.any(np.isfinite(leftValue)), msg="Test is meaningless")

                self.checkPickle(func, compare)

    def testArcLineSet(self):
        """Test pickling of ArcLineSet and its rows"""
        wavelength = self.rng.uniform(600, 900, self.numFibers)
        rows = [
            ArcLineSet.RowClass(fiberId=int(ff), wavelength=float(wl), x=0.1 * wl, y=0.2 * wl, flag=False)
            for ff, wl in zip(self.fiberId, wavelength)
        ]
        lines = ArcLineSet.fromRows(rows)
        copy = self.checkPickle(lines)
        self.assertEqual(len(copy), self.numFibers)
        self.checkPickle(rows[0])
        assertObjectsEqual(self, list(copy), list(lines))

    def testLsfLineSet(self):
        """Test pickling of LsfLineSet and its rows"""
        rows = [LsfLineSet.RowClass(fiberId=int(ff), wavelength=600.0 + ff) for ff in self.fiberId]
        lines = LsfLineSet.fromRows(rows)
        copy = self.checkPickle(lines)
        self.assertEqual(len(copy), self.numFibers)
        self.checkPickle(rows[0])

    def testReferenceLineSet(self):
        """Test pickling of ReferenceLineSet rows

        Pickling of ``ReferenceLineSet`` is tested in test_ReferenceLineSet.py.
        """
        row = ReferenceLineSet.RowClass(description="Ne I", wavelength=640.2248, intensity=1234.5)
        self.checkPickle(row)

    def testLsf(self):
        """Test pickling of Lsf and LsfDict"""
        lsfs = [
            GaussianLsf(self.length, 1.2),
            FixedEmpiricalLsf(GaussianKernel1D(1.3), self.length),
        ]
        for lsf in lsfs:
            with self.subTest(lsf=type(lsf).__name__):

                def compare(left: Lsf, right: Lsf):
                    self.assertEqual(left.length, right.length)
                    self.assertFloatsEqual(left.computeArray(12.3), right.computeArray(12.3))

                self.checkPickle(lsf, compare)

        lsfDict = LsfDict({int(ff): GaussianLsf(self.length, 1.0 + 0.01 * ff) for ff in self.fiberId})
        copy = self.checkPickle(lsfDict, lambda left, right: None)
        self.assertEqual(set(copy.keys()), set(lsfDict.keys()))
        for ff in self.fiberId:
            self.assertFloatsEqual(copy[ff].computeArray(12.3), lsfDict[ff].computeArray(12.3))

    def testSkyModel(self):
        """Test pickling of SkyModel"""
        sky = SkyModel(np.linspace(600, 900, self.length), self.rng.uniform(size=self.length))
        self.checkPickle(sky)

    def testCoverage(self):
        """Test that every drp_stella storage class has its pickling tested

        The python types for the storage classes are read from the obs_pfs
        package's ``butler.yaml``, and compared with ``PICKLE_TESTS``.
        """
        filename = os.path.join(lsst.utils.getPackageDir("obs_pfs"), "gen3", "butler.yaml")
        with open(filename) as fd:
            config = yaml.safe_load(fd)
        pytypes = set()
        for storageClass in config["storageClasses"].values():
            pytype = storageClass.get("pytype") if isinstance(storageClass, dict) else None
            if pytype and pytype.startswith("pfs.drp.stella."):
                pytypes.add(pytype)
        self.assertGreater(len(pytypes), 0)

        for pytype in pytypes - set(PICKLE_TESTS):
            # Python types that can't be imported can't be data products
            moduleName, className = pytype.rsplit(".", 1)
            with self.subTest(pytype=pytype), self.assertRaises((ImportError, AttributeError)):
                getattr(importlib.import_module(moduleName), className)


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    runTests(globals())
