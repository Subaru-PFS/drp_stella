
import numpy as np

import lsst.utils.tests
from lsst.afw.image import ExposureF, VisitInfo
from lsst.obs.pfs.cti import TrapModel
from lsst.obs.pfs.loadCamera import loadCamera

from pfs.drp.stella.ctiLadder import MeasureCtiLadderTask, assembledTransfers, lineStatistics, processStamps
from pfs.drp.stella.fitCti import FitCtiTask, bestDensities
from pfs.drp.stella.referenceLine import ReferenceLineSet, ReferenceLineSource, ReferenceLineStatus
from pfs.drp.stella.synthetic import SyntheticConfig, makeSpectrumImage, makeSyntheticDetectorMap
from pfs.drp.stella.tests.utils import runTests


class ProcessStampsTestCase(lsst.utils.tests.TestCase):
    """Tests of the stamp processing for the CTI fit"""

    def setUp(self):
        self.rng = np.random.RandomState(12345)
        self.model = TrapModel(np.array([4.0e-3]), np.array([0.5]), np.array([0.2]), 10.0)

    def testProcessStamps(self):
        """Test that stamps processed side by side match processing singly"""
        numStamps, numRows, numColumns = 5, 41, 5
        stamps = self.rng.normal(20.0, 4.0, (numStamps, numRows, numColumns))
        stamps[:, numRows // 2] += 3000.0
        transfers = np.arange(numRows)[None, :] + 500.0 * np.arange(numStamps)[:, None] + 48.0
        flip = np.array([False, True, False, True, False])
        maxTransfers = np.full(numStamps, 4299.0)
        for invert in (False, True):
            result = processStamps(stamps, transfers, flip, self.model, maxTransfers, invert=invert)
            for ii in range(numStamps):
                single = stamps[ii].copy()
                function = self.model.correct if invert else self.model.simulate
                args = (single, transfers[ii].copy(), flip[ii]) + ((3,) if invert else ()) + (4299.0,)
                function(*args)
                self.assertFloatsAlmostEqual(result[ii], single, atol=1.0e-10, rtol=0.0)

        # Readout moves the line away from the amplifier
        simulated = processStamps(stamps, transfers, flip, self.model, maxTransfers)
        shift = lineStatistics(simulated)["centroid"] - lineStatistics(stamps)["centroid"]
        self.assertTrue(np.all(shift[~flip] > 0))
        self.assertTrue(np.all(shift[flip] < 0))

    def testBestDensities(self):
        """Test the non-negative least-squares solution"""
        gram = np.array([[2.0, 0.5], [0.5, 1.0]])
        truth = np.array([0.7, 1.3])
        densities, _ = bestDensities(gram, gram @ truth)
        self.assertFloatsAlmostEqual(densities, truth, atol=1.0e-12)
        densities, _ = bestDensities(gram, gram @ np.array([1.0, -1.0]))
        self.assertTrue(np.all(densities >= 0))


class CtiLadderTestCase(lsst.utils.tests.TestCase):
    """End-to-end test: measure a synthetic arc ladder, and fit the traps"""

    def setUp(self):
        self.rng = np.random.RandomState(54321)
        self.detector = loadCamera()["b1"]
        bbox = self.detector.getBBox()
        self.synth = SyntheticConfig()
        self.synth.width = bbox.getWidth()
        self.synth.height = bbox.getHeight()
        self.synth.separation = 150.0
        self.synth.slope = 0.0
        self.minWl, self.maxWl = 400.0, 650.0
        self.detectorMap = makeSyntheticDetectorMap(self.synth, self.minWl, self.maxWl)
        self.lineRows = np.arange(200.0, self.synth.height - 200, 97.3)
        self.wavelength = self.minWl + (self.maxWl - self.minWl) * self.lineRows / (self.synth.height - 1)
        self.lineFlux = 1500.0  # electrons per second
        self.exptimes = (1.0, 3.0, 10.0, 30.0)
        self.tau = 0.5
        self.beta = 0.2
        self.density = 4.0e-3
        self.model = TrapModel(np.array([self.density]), np.array([self.tau]), np.array([self.beta]), 10.0)

    def makeExposure(self, exptime: float) -> ExposureF:
        """Make an arc exposure read out through the traps"""
        sigma = 4.321 / (2 * np.sqrt(2 * np.log(2)))
        yy = np.arange(self.synth.height, dtype=float)
        spectrum = np.zeros(self.synth.height)
        for row in self.lineRows:
            spectrum += np.exp(-0.5 * ((yy - row) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
        spectrum *= self.lineFlux * exptime
        image = makeSpectrumImage(
            spectrum.astype(np.float32),
            self.synth.dims,
            self.synth.traceCenters,
            self.synth.traceOffset,
            self.synth.fwhm,
        ).array.astype(float)
        for index, amp in enumerate(self.detector):
            box = amp.getBBox()
            rows = np.arange(box.getMinY(), box.getMaxY() + 1)
            transfers = assembledTransfers(self.detector, index, rows)
            sub = np.ascontiguousarray(
                image[box.getMinY() : box.getMaxY() + 1, box.getMinX() : box.getMaxX() + 1]
            )
            self.model.simulate(sub, transfers, False, amp.getRawBBox().getHeight() - 1.0)
            image[box.getMinY() : box.getMaxY() + 1, box.getMinX() : box.getMaxX() + 1] = sub
        image += self.rng.normal(0.0, 4.0, image.shape)
        exposure = ExposureF(self.detector.getBBox())
        exposure.image.array[:] = image
        exposure.setDetector(self.detector)
        exposure.info.setVisitInfo(VisitInfo(exposureTime=exptime))
        return exposure

    def testLadder(self):
        """Test that the ladder measures the shifts, and the fit recovers the traps"""
        lines = ReferenceLineSet.fromColumns(
            wavelength=self.wavelength,
            intensity=np.ones_like(self.wavelength),
            intensityErr=0.1,
            status=ReferenceLineStatus.GOOD,
            description="Fake",
            transition=None,
            source=ReferenceLineSource.NONE,
        )
        exposures = {100 + ii: self.makeExposure(exptime) for ii, exptime in enumerate(self.exptimes)}
        lamps = {visit: "Fake" for visit in exposures}

        task = MeasureCtiLadderTask()
        task.readReferenceLines = lambda *args, **kwargs: lines
        ladder = task.run(exposures, lamps, self.detectorMap, "b", 1).ladder
        numLines = len(self.lineRows) * self.synth.numFibers
        self.assertGreater(len(set(ladder["lineId"])), 0.8 * numLines)
        self.assertEqual(set(ladder["referenceVisit"]), {103})
        self.assertEqual(set(ladder["visit"]), {100, 101, 102})
        self.assertEqual(ladder["stamp"].shape[1:], (91, 7))

        # The faint lines high on the detector are shifted
        faint = (ladder["visit"] == 100) & (ladder["row"] > 2000)
        self.assertGreater(np.median(ladder["shift"][faint]), 0.01)

        # Fit, with tau and beta fixed
        config = FitCtiTask.ConfigClass()
        config.tau = [self.tau]
        config.beta = [self.beta]
        result = FitCtiTask(config=config).run({("b", 1): ladder})
        params = result.ctiParams["devices"]["b1"]["parallel"]
        self.assertEqual(params["tau"], [self.tau])
        self.assertEqual(params["beta"], [self.beta])
        self.assertGreater(params["deltaChi2"], 100)
        for amp, values in params["amps"].items():
            if values["numMeasurements"] < 100:
                continue
            self.assertFloatsAlmostEqual(values["density"][0], self.density, rtol=0.3)

        # The correction leaves little shift
        summary = result.summary
        self.assertGreater(len(summary), 0)
        self.assertLess(np.max(np.abs(summary["corrected"])), 0.02)


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    runTests(globals())
