"""Tests of pfs.drp.stella.calibLookup"""

import os
import shutil
import sys
import tempfile
import unittest

import astropy.time
import astropy.units as u

import lsst.utils.tests
from lsst.daf.butler import Butler, CollectionType, Config, DatasetType, DimensionConfig, Timespan
from lsst.obs.pfs.PrimeFocusSpectrograph import PrimeFocusSpectrograph
from lsst.utils import getPackageDir

from pfs.drp.stella.calibLookup import CalibCandidate, checkCalibLookup, getReduceExposureCalibs
from pfs.drp.stella.calibLookup import resolveCalib

display = None

T0 = astropy.time.Time("2026-01-10T00:00:00", scale="tai")


def hours(value: float) -> astropy.time.Time:
    """Return the time ``value`` hours after ``T0``"""
    return T0 + value * u.hour


class ResolveCalibTestCase(lsst.utils.tests.TestCase):
    """Tests of resolveCalib, which reproduces the butler's lookup"""

    def setUp(self):
        self.exposure = Timespan(hours(10), hours(10.25))

    def testOrder(self):
        """The first collection with a valid candidate wins"""
        candidates = {
            "calibs": [CalibCandidate("run1", Timespan(hours(0), hours(24)))],
            "defaults": [CalibCandidate("run2", Timespan(None, None))],
        }
        status, collection, found = resolveCalib(["calibs", "defaults"], candidates, self.exposure)
        self.assertEqual(status, "found")
        self.assertEqual(collection, "calibs")
        self.assertEqual(found.run, "run1")

    def testFallback(self):
        """A candidate that isn't valid for the exposure is skipped"""
        candidates = {
            "calibs": [CalibCandidate("run1", Timespan(hours(24), hours(48)))],
            "defaults": [CalibCandidate("run2", Timespan(None, None))],
        }
        status, collection, found = resolveCalib(["calibs", "defaults"], candidates, self.exposure)
        self.assertEqual(status, "found")
        self.assertEqual(collection, "defaults")
        self.assertEqual(found.run, "run2")

    def testRun(self):
        """A dataset in a RUN collection is valid at all times"""
        candidates = {"run": [CalibCandidate("run", None)]}
        status, collection, found = resolveCalib(["run"], candidates, self.exposure)
        self.assertEqual(status, "found")
        self.assertEqual(collection, "run")
        self.assertIsNone(found.timespan)

    def testAmbiguous(self):
        """An exposure that straddles two validity ranges is ambiguous"""
        candidates = {
            "calibs": [
                CalibCandidate("run1", Timespan(hours(0), hours(10.1))),
                CalibCandidate("run2", Timespan(hours(10.1), hours(24))),
            ],
            "defaults": [CalibCandidate("run3", Timespan(None, None))],
        }
        status, collection, found = resolveCalib(["calibs", "defaults"], candidates, self.exposure)
        self.assertEqual(status, "ambiguous")
        self.assertEqual(collection, "calibs")
        self.assertIsNone(found)

    def testMissing(self):
        """No candidate anywhere"""
        status, collection, found = resolveCalib(["calibs"], {}, self.exposure)
        self.assertEqual(status, "missing")
        self.assertIsNone(collection)
        self.assertIsNone(found)


class CheckCalibLookupTestCase(lsst.utils.tests.TestCase):
    """Test of checkCalibLookup against a butler repository"""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        obsPfsDir = getPackageDir("obs_pfs")
        config = Config(os.path.join(obsPfsDir, "gen3", "butler.yaml"))
        dimensionConfig = DimensionConfig(os.path.join(obsPfsDir, "gen3", "dimensions.yaml"))
        Butler.makeRepo(self.root, config=config, dimensionConfig=dimensionConfig)
        self.butler = Butler(self.root, writeable=True)
        registry = self.butler.registry
        instrument = PrimeFocusSpectrograph()
        instrument.register(registry)
        name = instrument.getName()

        registry.insertDimensionData("pfs_design_id", dict(instrument=name, value=1))
        registry.insertDimensionData("dither", dict(instrument=name, value=0))
        # Visit 1 is in the first epoch, visit 2 in the second, and visit 3 straddles the boundary
        self.visits = {1: (1.0, 1.25), 2: (30.0, 30.25), 3: (23.9, 24.1)}
        for visit, (begin, end) in self.visits.items():
            registry.insertDimensionData(
                "visit",
                dict(
                    instrument=name,
                    id=visit,
                    obs_id=str(visit),
                    pfs_design_id=1,
                    dither=0,
                    timespan=Timespan(hours(begin), hours(end)),
                ),
            )

        universe = registry.dimensions
        raw = registry.getDatasetType("raw")  # Registered with the instrument
        registry.registerRun("raw")
        registry.insertDatasets(
            raw,
            [
                dict(instrument=name, visit=visit, arm=arm, spectrograph=1)
                for visit in self.visits
                for arm in ("b", "r")
            ],
            run="raw",
        )

        detectorMap = DatasetType(
            "detectorMap_calib",
            ("instrument", "arm", "spectrograph"),
            "DetectorMap",
            universe=universe,
            isCalibration=True,
        )
        registry.registerDatasetType(detectorMap)

        def certify(run: str, collection: str, arm: str, timespan: Timespan):
            """Make a detectorMap in a RUN, and certify it"""
            registry.registerRun(run)
            registry.registerCollection(collection, CollectionType.CALIBRATION)
            refs = registry.insertDatasets(
                detectorMap, [dict(instrument=name, arm=arm, spectrograph=1)], run=run
            )
            registry.certify(collection, refs, timespan)

        # Propagated calibs for r1 in two epochs; b1 only in the first
        certify("psfMatch/e1/r", "calibs", "r", Timespan(hours(0), hours(24)))
        certify("psfMatch/e2/r", "calibs", "r", Timespan(hours(24), hours(48)))
        certify("psfMatch/e1/b", "calibs", "b", Timespan(hours(0), hours(24)))
        # Production calibs for both, always valid
        certify("production/r", "defaults", "r", Timespan(None, None))
        certify("production/b", "defaults", "b", Timespan(None, None))

    def tearDown(self):
        del self.butler
        shutil.rmtree(self.root, ignore_errors=True)

    def testLookup(self):
        """Each (visit, camera) is attributed to the right collection"""
        results = checkCalibLookup(
            self.root,
            ["calibs", "defaults"],
            "visit IN (1, 2, 3)",
            datasetTypes=["detectorMap_calib"],
            rawCollections=["raw"],
        )
        lookup = {(rr.visit, rr.camera): rr for rr in results}
        self.assertEqual(len(lookup), 6)

        self.assertEqual(lookup[1, "r1"].collection, "calibs")
        self.assertEqual(lookup[1, "r1"].run, "psfMatch/e1/r")
        self.assertEqual(lookup[2, "r1"].run, "psfMatch/e2/r")
        self.assertEqual(lookup[1, "b1"].run, "psfMatch/e1/b")
        # b1 has no propagated calib for the second epoch: falls back to the production calib
        self.assertEqual(lookup[2, "b1"].collection, "defaults")
        self.assertEqual(lookup[2, "b1"].run, "production/b")
        # Visit 3 straddles the r1 epochs: the butler refuses this
        self.assertEqual(lookup[3, "r1"].status, "ambiguous")
        self.assertEqual(lookup[3, "r1"].collection, "calibs")

        # Agrees with the butler, where the butler finds a single calib
        for (visit, camera), rr in lookup.items():
            if rr.status != "found":
                continue
            ref = self.butler.registry.findDataset(
                "detectorMap_calib",
                instrument="PFS",
                arm=rr.arm,
                spectrograph=rr.spectrograph,
                collections=["calibs", "defaults"],
                timespan=Timespan(hours(self.visits[visit][0]), hours(self.visits[visit][1])),
            )
            self.assertEqual(ref.run, rr.run, msg=f"{visit} {camera}")

    def testMissing(self):
        """A calib in none of the collections is missing"""
        results = checkCalibLookup(
            self.root,
            ["calibs"],
            "visit = 2 AND arm = 'b'",
            datasetTypes=["detectorMap_calib"],
            rawCollections=["raw"],
        )
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].status, "missing")

    def testPerArm(self):
        """A calibration for an arm (not a camera) is found for each camera"""
        registry = self.butler.registry
        fiberNorms = DatasetType(
            "fiberNorms_calib",
            ("instrument", "arm"),
            "PfsFiberNorms",
            universe=registry.dimensions,
            isCalibration=True,
        )
        registry.registerDatasetType(fiberNorms)
        registry.registerRun("fiberNorms")
        registry.registerCollection("norms", CollectionType.CALIBRATION)
        refs = registry.insertDatasets(fiberNorms, [dict(instrument="PFS", arm="r")], run="fiberNorms")
        registry.certify("norms", refs, Timespan(None, None))

        results = checkCalibLookup(
            self.root,
            ["norms"],
            "visit = 1",
            datasetTypes=["fiberNorms_calib"],
            rawCollections=["raw"],
        )
        lookup = {rr.camera: rr for rr in results}
        self.assertEqual(lookup["r1"].status, "found")
        self.assertEqual(lookup["r1"].run, "fiberNorms")
        self.assertEqual(lookup["b1"].status, "missing")


class GetReduceExposureCalibsTestCase(lsst.utils.tests.TestCase):
    """Test of getReduceExposureCalibs"""

    def test(self):
        calibs = getReduceExposureCalibs()
        for name in ("detectorMap_calib", "fiberProfiles", "imagePsf", "fiberNorms_calib"):
            self.assertIn(name, calibs)
        self.assertNotIn("pfsConfig", calibs)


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
