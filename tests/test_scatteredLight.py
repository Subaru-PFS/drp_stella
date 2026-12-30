import numpy as np

import lsst.utils.tests
import lsst.afw.image

from pfs.datamodel import Identity
from pfs.drp.stella import SpectrumSet
from pfs.drp.stella.scatteredLight import GhostConfig, GhostModel, ScatteredLightConfig, ScatteredLightModel
from pfs.drp.stella.scatteredLight import ScatteredLightTask
from pfs.drp.stella.synthetic import SyntheticConfig, makeSyntheticDetectorMap
from pfs.drp.stella.tests.utils import runTests


class ScatteredLightTestCase(lsst.utils.tests.TestCase):
    def setUp(self):
        self.synthConfig = SyntheticConfig()
        self.detectorMap = makeSyntheticDetectorMap(self.synthConfig)
        height = self.synthConfig.height

        spectra = SpectrumSet(len(self.detectorMap), height)
        for ii, fiberId in enumerate(self.detectorMap.fiberId):
            spectrum = spectra[ii]
            spectrum.fiberId = fiberId
            spectrum.flux = np.full(height, 1000.0, dtype=np.float32)
            spectrum.variance = np.full(height, 1000.0, dtype=np.float32)
            spectrum.norm = np.ones(height, dtype=np.float32)
            spectrum.wavelength = self.detectorMap.getWavelength(fiberId)
            spectra[ii] = spectrum
        self.pfsArm = spectra.toPfsArm(Identity(visit=12345, arm="r", spectrograph=1))

        self.image = lsst.afw.image.MaskedImageF(self.synthConfig.width, height)
        self.image.image.array[:] = 0.0

    def makeTask(self, top=None, bottom=None):
        """Make a ScatteredLightTask with a small kernel

        Parameters
        ----------
        top, bottom : `float`, optional
            Scale factors for camera ``r1``; the defaults if not given.
        """
        config = ScatteredLightTask.ConfigClass()
        config.halfSize = 64
        if top is not None:
            config.top["r1"] = top
        if bottom is not None:
            config.bottom["r1"] = bottom
        return ScatteredLightTask(config=config)

    def testMetadata(self):
        """The applied scale factors and the subtracted model are in the
        task metadata"""
        task = self.makeTask()
        model = task.run(self.image, self.pfsArm, self.detectorMap).model

        metadata = task.metadata
        self.assertEqual(metadata["top"], task.config.top["r1"])
        self.assertEqual(metadata["bottom"], task.config.bottom["r1"])
        self.assertGreater(metadata["modelMean"], 0.0)
        self.assertFloatsAlmostEqual(metadata["modelMean"], np.mean(model.array), rtol=1.0e-6)
        self.assertFloatsAlmostEqual(metadata["modelMax"], np.max(model.array), rtol=1.0e-6)
        self.assertGreater(metadata["modelMax"], metadata["modelMean"])
        # The model is what was subtracted from the image
        self.assertFloatsAlmostEqual(np.mean(self.image.image.array), -metadata["modelMean"], rtol=1.0e-5)

    def testMetadataZeroScale(self):
        """Nothing subtracted: the metadata says so"""
        task = self.makeTask(top=0.0, bottom=0.0)
        self.assertIsNone(task.run(self.image, self.pfsArm, self.detectorMap).model)

        metadata = task.metadata
        self.assertEqual(metadata["top"], 0.0)
        self.assertEqual(metadata["bottom"], 0.0)
        self.assertEqual(metadata["modelMean"], 0.0)
        self.assertEqual(metadata["modelMax"], 0.0)
        self.assertFloatsEqual(self.image.image.array, 0.0)

    def testGhostWithZeroScale(self):
        """A ghost is subtracted even when the kernel's scale is zero"""
        task = self.makeTask(top=0.0, bottom=0.0)
        ghostConfig = GhostConfig()
        ghostConfig.alphaX = ghostConfig.alphaY = 50.0
        ghostConfig.amplitude = [0.01]*4
        ghostConfig.binSize = 4
        ghostConfig.pad = 64
        task.config.ghost["r1"] = ghostConfig
        model = task.run(self.image, self.pfsArm, self.detectorMap).model
        self.assertIsNotNone(model)
        self.assertGreater(task.metadata["modelMean"], 0.0)
        meanImage = np.mean(self.image.image.array)
        self.assertFloatsAlmostEqual(meanImage, -task.metadata["modelMean"], rtol=1.0e-5)


class GhostTestCase(lsst.utils.tests.TestCase):
    """Tests of the ghost component of the scattered light model"""
    height = 1024
    width = 1024

    def makeSource(self, points):
        """Image with point sources of unit flux at (y, x) positions"""
        source = np.zeros((self.height, self.width))
        for yy, xx in points:
            source[yy, xx] = 1.0
        return source

    def centroid(self, image):
        yy, xx = np.mgrid[:self.height, :self.width]
        total = image.sum()
        return (image*yy).sum()/total, (image*xx).sum()/total

    def testNull(self):
        """A ghost with zero amplitude contributes nothing"""
        ghost = GhostModel()
        self.assertTrue(ghost.isNull)
        image = ghost.calculateImage(self.makeSource([(500, 500)]))
        self.assertFloatsEqual(image, 0.0)

    def testPositionAndFlux(self):
        """The ghost lands at centre + mag*(source - centre) + offset, with the requested flux"""
        amplitude = 0.05
        ghost = GhostModel(dx=30.0, dy=-50.0, alphaX=20.0, alphaY=30.0, beta=5.0, magX=0.5, magY=0.8,
                           amplitude=(amplitude,)*4, binSize=4, pad=64)
        point = (400, 700)
        image = ghost.calculateImage(self.makeSource([point]))
        self.assertFloatsAlmostEqual(image.sum(), amplitude, rtol=1.0e-3)
        center = (0.5*(self.height - 1), 0.5*(self.width - 1))
        # The source is binned, so it is moved to the centre of its bin
        binned = [(pp//4 + 0.5)*4 - 0.5 for pp in point]
        expect = [cc + mm*(pp - cc) + dd for cc, mm, pp, dd in zip(center, (0.8, 0.5), binned, (-50.0, 30.0))]
        self.assertFloatsAlmostEqual(np.array(self.centroid(image)), np.array(expect), atol=1.0)

    def testAmplitudeVariation(self):
        """The amplitude follows the piecewise-linear nodes in slit position and row"""
        # Ghost only from the left end of the slit (u = -1) and the bottom of the detector (t = 0)
        ghost = GhostModel(alphaX=20.0, alphaY=20.0, beta=5.0, uNodes=(-1.0, 1.0), tNodes=(0.0, 1.0),
                           amplitude=(1.0, 0.0, 0.0, 0.0), binSize=4, pad=64)
        for yy, xx in ((100, 100), (900, 100), (100, 900), (512, 256)):
            image = ghost.calculateImage(self.makeSource([(yy, xx)]))
            # The source is moved to the centre of its bin
            yBin = (yy//4 + 0.5)*4 - 0.5
            xBin = (xx//4 + 0.5)*4 - 0.5
            uu = (xBin - 0.5*(self.width - 1))/(0.5*self.width)
            tt = yBin/(self.height - 1)
            expect = 0.5*(1 - uu)*(1 - tt)
            self.assertFloatsAlmostEqual(image.sum(), expect, rtol=1.0e-3)

    def testConfig(self):
        """The config produces the ghost only for the cameras listed"""
        config = ScatteredLightConfig()
        self.assertIsNone(config.getModel("b", 4).ghost)
        ghostConfig = GhostConfig()
        ghostConfig.dy = -200.0
        ghostConfig.amplitude = [0.1, 0.2, 0.3, 0.4]
        config.ghost["b4"] = ghostConfig
        config.innerRadius["b4"] = 12.0
        config.validate()
        model = config.getModel("b", 4)
        self.assertEqual(model.ghost.dy, -200.0)
        self.assertEqual(model.ghost.amplitude, (0.1, 0.2, 0.3, 0.4))
        self.assertEqual(model.innerRadius, 12.0)
        self.assertIsNone(config.getModel("b", 1).ghost)
        self.assertEqual(config.getModel("b", 1).innerRadius, 0.0)

    def testScaleDates(self):
        """The ghost amplitude is interpolated in time, and held constant outside the dates"""
        ghostConfig = GhostConfig()
        ghostConfig.amplitude = [0.1, 0.2, 0.3, 0.4]
        ghostConfig.scaleDates = ["2026-01-01", "2026-01-11"]
        ghostConfig.scaleValues = [0.2, 1.0]
        config = ScatteredLightConfig()
        config.ghost["r4"] = ghostConfig
        config.validate()
        for obsTime, scale in (("2025-06-01T00:00:00", 0.2), ("2026-01-06T00:00:00", 0.6),
                               ("2027-01-01T00:00:00", 1.0), (None, 1.0), ("UNKNOWN", 1.0)):
            model = config.getModel("r", 4, obsTime)
            expect = scale*np.array([0.1, 0.2, 0.3, 0.4])
            self.assertFloatsAlmostEqual(np.array(model.ghost.amplitude), expect, rtol=1e-12)
        ghostConfig.scaleValues = [1.0]
        with self.assertRaises(ValueError):
            ghostConfig.validate()
        ghostConfig.scaleDates = ["2026-01-11", "2026-01-01"]
        ghostConfig.scaleValues = [1.0, 0.2]
        with self.assertRaises(ValueError):
            ghostConfig.validate()

    def testBadAmplitude(self):
        """The number of amplitudes must match the nodes, in the model and in the config"""
        with self.assertRaises(ValueError):
            GhostModel(uNodes=(-1.0, 0.0, 1.0), tNodes=(0.0, 1.0), amplitude=(0.0,)*4)
        ghostConfig = GhostConfig()
        ghostConfig.uNodes = [-1.0, 0.0, 1.0]
        with self.assertRaises(ValueError):
            ghostConfig.validate()

    def testBadNodes(self):
        """The nodes must be strictly increasing"""
        for uNodes in ((1.0, -1.0), (0.0, 0.0), ()):
            with self.assertRaises(ValueError):
                GhostModel(uNodes=uNodes, tNodes=(0.0, 1.0), amplitude=(0.0,)*(2*len(uNodes)))
        ghostConfig = GhostConfig()
        ghostConfig.tNodes = [1.0, 0.0]
        with self.assertRaises(ValueError):
            ghostConfig.validate()

    def testSingleNode(self):
        """A single node means no dependence on that coordinate"""
        ghost = GhostModel(alphaX=20.0, alphaY=20.0, beta=5.0, uNodes=(-1.0, 1.0), tNodes=(0.5,),
                           amplitude=(0.1, 0.1), binSize=4, pad=64)
        for yy, xx in ((100, 512), (900, 512)):
            image = ghost.calculateImage(self.makeSource([(yy, xx)]))
            self.assertFloatsAlmostEqual(image.sum(), 0.1, rtol=1.0e-3)


class InnerRadiusTestCase(lsst.utils.tests.TestCase):
    def testInnerRadius(self):
        """The kernel is zero within innerRadius, and unchanged outside"""
        full = ScatteredLightModel(halfSize=64).makeKernel()
        cut = ScatteredLightModel(halfSize=64, innerRadius=12.0).makeKernel()
        dx, dy = np.meshgrid(np.arange(-64, 65), np.arange(-64, 65))
        inside = dx**2 + dy**2 < 12**2
        self.assertFloatsEqual(cut[inside], 0.0)
        self.assertFloatsEqual(cut[~inside], full[~inside])

    def testTaper(self):
        """The taper is zero inside innerRadius - taperWidth, one outside innerRadius, monotonic between"""
        full = ScatteredLightModel(halfSize=64).makeKernel()
        model = ScatteredLightModel(halfSize=64, innerRadius=10.0, taperWidth=6.0)
        tapered = model.makeKernel()
        dx, dy = np.meshgrid(np.arange(-64, 65), np.arange(-64, 65))
        rr = np.hypot(dx, dy)
        self.assertFloatsEqual(tapered[rr <= 4.0], 0.0)
        self.assertFloatsEqual(tapered[rr >= 10.0], full[rr >= 10.0])
        radii = np.linspace(0.0, 12.0, 121)
        self.assertTrue(np.all(np.diff(model.taper(radii)) >= 0))
        self.assertFloatsAlmostEqual(model.taper(np.array([7.0])), np.array([0.5]), atol=1e-12)
        # taperWidth = 0 is the hard cut
        hard = ScatteredLightModel(halfSize=64, innerRadius=12.0, taperWidth=0.0).makeKernel()
        cut = ScatteredLightModel(halfSize=64, innerRadius=12.0).makeKernel()
        self.assertFloatsEqual(hard, cut)

    def testTaperConfig(self):
        """taperWidth is passed from the config to the model"""
        config = ScatteredLightConfig()
        config.innerRadius["r1"] = 10.0
        config.taperWidth["r1"] = 6.0
        self.assertEqual(config.getModel("r", 1).taperWidth, 6.0)
        self.assertEqual(config.getModel("r", 2).taperWidth, 0.0)

    def testScaleSourceConfig(self):
        """scaleSource is passed from the config to the model; off by default"""
        config = ScatteredLightConfig()
        config.scaleSource["r4"] = True
        self.assertTrue(config.getModel("r", 4).scaleSource)
        self.assertFalse(config.getModel("r", 1).scaleSource)


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    runTests(globals())
