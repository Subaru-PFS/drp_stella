import types

import lsst.utils.tests
from lsst.pipe.base import Struct

from pfs.drp.stella.fitImagePsf import FitImagePsfQaTask, FitImagePsfTask
from pfs.drp.stella.tests.utils import runTests


class FakeRef:
    """Stand-in for a `DatasetRef`

    Parameters
    ----------
    name : `str`
        Dataset type name.
    visit : `int`, optional
        Visit number, for per-visit datasets.
    """

    def __init__(self, name: str, visit: int | None = None):
        self.name = name
        self.visit = visit
        self.dataId = FakeDataId(dict(visit=visit) if visit is not None else {})

    def __repr__(self):
        return f"FakeRef({self.name}, {self.visit})"


class FakeDataId(dict):
    """Stand-in for a `DataCoordinate`, with ``arm`` and ``spectrograph``"""

    arm = types.SimpleNamespace(name="r")
    spectrograph = types.SimpleNamespace(num=1)


class FakeButler:
    """Stand-in for a `QuantumContext`

    ``get`` returns a string identifying the dataset, and ``put`` records the
    dataset written for each reference.
    """

    def __init__(self):
        self.written = {}

    def get(self, ref: FakeRef) -> str:
        return f"{ref.name}-{ref.visit}"

    def put(self, obj, ref: FakeRef):
        self.written[(ref.name, ref.visit)] = obj


class RunQuantumTestCase(lsst.utils.tests.TestCase):
    """Test that per-visit outputs are written to the visit they came from

    The inputs and outputs are provided in different (scrambled) orders.
    """

    def setUp(self):
        self.visits = [3, 1, 2]
        self.butler = FakeButler()

    def makeRefs(self, name, visits):
        return [FakeRef(name, vv) for vv in visits]

    def testFit(self):
        task = FitImagePsfTask(config=FitImagePsfTask.ConfigClass())

        def run(exposures, pfsConfigs, detectorMap, arm=None, spectrograph=None):
            self.assertEqual(detectorMap, "detectorMap-1")  # From the first visit
            for exp, pfsConfig in zip(exposures, pfsConfigs):
                self.assertEqual(exp.split("-")[1], pfsConfig.split("-")[1])
            return Struct(
                psf="psf",
                adjustedDetectorMaps=[f"adjusted-{exp}" for exp in exposures],
                candidates="candidates",
            )

        task.run = run
        inputRefs = types.SimpleNamespace(
            exposures=self.makeRefs("calexp", self.visits),
            pfsConfigs=self.makeRefs("pfsConfig", [2, 3, 1]),
            detectorMaps=self.makeRefs("detectorMap", [2, 1, 3]),
        )
        outputRefs = types.SimpleNamespace(
            psf=FakeRef("psf"),
            adjustedDetectorMaps=self.makeRefs("adjusted", [1, 3, 2]),
            candidates=FakeRef("candidates"),
        )
        task.runQuantum(self.butler, inputRefs, outputRefs)
        for vv in self.visits:
            self.assertEqual(self.butler.written[("adjusted", vv)], f"adjusted-calexp-{vv}")
        self.assertEqual(self.butler.written[("candidates", None)], "candidates")

    def testQa(self):
        task = FitImagePsfQaTask(config=FitImagePsfQaTask.ConfigClass())

        def run(exposures, pfsConfigs, detectorMaps, psf, arm=None, candidates=None):
            self.assertEqual(candidates, "candidates-None")
            for exp, pfsConfig, detMap in zip(exposures, pfsConfigs, detectorMaps):
                self.assertEqual(exp.split("-")[1], pfsConfig.split("-")[1])
                self.assertEqual(exp.split("-")[1], detMap.split("-")[1])
            return Struct(
                qualityPlot="quality",
                spatialPlot="spatial",
                residuals=[f"residual-{exp}" for exp in exposures],
            )

        task.run = run
        inputRefs = types.SimpleNamespace(
            exposures=self.makeRefs("calexp", self.visits),
            pfsConfigs=self.makeRefs("pfsConfig", [2, 3, 1]),
            detectorMaps=self.makeRefs("detectorMap", [1, 2, 3]),
            psf=FakeRef("psf"),
            candidates=FakeRef("candidates"),
        )
        outputRefs = types.SimpleNamespace(
            qualityPlot=FakeRef("qualityPlot"),
            spatialPlot=FakeRef("spatialPlot"),
            residuals=self.makeRefs("residual", [2, 1, 3]),
        )
        task.runQuantum(self.butler, inputRefs, outputRefs)
        for vv in self.visits:
            self.assertEqual(self.butler.written[("residual", vv)], f"residual-calexp-{vv}")


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    runTests(globals())
