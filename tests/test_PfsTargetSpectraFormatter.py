"""Tests of reading drp_stella's spectra classes through obs_pfs's formatters

The formatter itself is tested in obs_pfs, using storage classes that don't
need drp_stella (which obs_pfs can't depend on). Here we check the standard
storage classes, whose components are drp_stella classes.
"""

import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

import lsst.utils.tests
from lsst.daf.butler import Butler, Config, DatasetType, DimensionConfig
from lsst.obs.pfs.PrimeFocusSpectrograph import PrimeFocusSpectrograph
from lsst.utils import getPackageDir
from pfs.datamodel import FluxTable, MaskHelper, Observations, Target, TargetType
from pfs.datamodel import PfsObject as PfsObjectDatamodel
from pfs.datamodel.drp import PfsCoadd
from pfs.drp.stella.datamodel import PfsObject
from pfs.drp.stella.datamodel.pfsTargetSpectra import PfsObjectSpectra


def makeRepo(root: str) -> Butler:
    """Make a butler repository with the PFS configuration

    Parameters
    ----------
    root : `str`
        Path at which to create the repository.

    Returns
    -------
    butler : `lsst.daf.butler.Butler`
        A writeable butler for the newly created repository.
    """
    obsPfsDir = getPackageDir("obs_pfs")
    config = Config(os.path.join(obsPfsDir, "gen3", "butler.yaml"))
    dimensionConfig = DimensionConfig(os.path.join(obsPfsDir, "gen3", "dimensions.yaml"))
    Butler.makeRepo(root, config=config, dimensionConfig=dimensionConfig)
    butler = Butler(root, writeable=True)
    PrimeFocusSpectrograph().register(butler.registry)
    return butler


def makeCoadd(objId: list[int], length: int = 100) -> PfsCoadd:
    """Make a `PfsCoadd` with random values

    Parameters
    ----------
    objId : `list` of `int`
        Object identifiers.
    length : `int`
        Length of each spectrum.

    Returns
    -------
    coadd : `PfsCoadd`
        Coadded spectra.
    """
    rng = np.random.default_rng(12345)
    flags = MaskHelper(BAD=0)
    wavelength = np.linspace(500, 1000, length)
    spectra = []
    for oo in objId:
        target = Target(1, 2, "3,4", oo, 0.1, 0.2, TargetType.SCIENCE, fiberFlux=dict(g=1.0))
        observations = Observations(
            np.array([123]),
            ["r"],
            np.array([1]),
            np.array([456]),
            np.array([oo]),
            np.zeros((1, 2)),
            np.zeros((1, 2)),
            ["2025-01-01T00:00:00"],
            np.array([900.0]),
        )
        fluxTable = FluxTable(
            wavelength,
            np.ones(length, dtype=np.float32),
            np.ones(length, dtype=np.float32),
            np.zeros(length, dtype=np.int32),
            flags,
        )
        spectra.append(
            PfsObjectDatamodel(
                target,
                observations,
                wavelength,
                rng.normal(size=length).astype(np.float32),
                np.zeros(length, dtype=np.int32),
                np.zeros(length, dtype=np.float32),
                np.ones((3, length), dtype=np.float32),
                np.eye(5, dtype=np.float32),
                flags,
                dict(FOO=1),
                fluxTable,
            )
        )
    return PfsCoadd(spectra, dict(BAR=2))


class PfsTargetSpectraFormatterTestCase(lsst.utils.tests.TestCase):
    """Test reading single spectra from a PfsCoadd through the butler"""

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="pfsTargetSpectraFormatter-")
        self.butler = makeRepo(os.path.join(self.root, "repo"))
        self.run = "u/test/coadd"
        self.butler.registry.registerRun(self.run)
        self.coadd = makeCoadd([10, 20, 30, 40])
        self.dataId = dict(instrument="PFS")
        datasetType = DatasetType("testCoadd", ("instrument",), "PfsCoadd", universe=self.butler.dimensions)
        self.butler.registry.registerDatasetType(datasetType)
        self.butler.put(self.coadd, "testCoadd", self.dataId, run=self.run)

    def tearDown(self):
        del self.butler
        shutil.rmtree(self.root, ignore_errors=True)

    def testFull(self):
        """Read the full dataset with the standard storage class"""
        coadd = self.butler.get("testCoadd", dataId=self.dataId, collections=self.run)
        self.assertIsInstance(coadd, PfsObjectSpectra)
        self.assertEqual([target.objId for target in coadd], [10, 20, 30, 40])

    def testSingle(self):
        """Read a single spectrum with the standard storage class"""
        spectrum = self.butler.get(
            "testCoadd.single", dataId=self.dataId, collections=self.run, parameters=dict(objId=30)
        )
        self.assertIsInstance(spectrum, PfsObject)
        expected = self.coadd[30]
        self.assertEqual(spectrum.target, expected.target)
        np.testing.assert_array_equal(spectrum.flux, expected.flux)
        np.testing.assert_array_equal(spectrum.covar, expected.covar)
        self.assertEqual(spectrum.observations.visit.tolist(), expected.observations.visit.tolist())
        self.assertEqual(spectrum.metadata, expected.metadata)


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    setup_module(sys.modules["__main__"])
    unittest.main()
