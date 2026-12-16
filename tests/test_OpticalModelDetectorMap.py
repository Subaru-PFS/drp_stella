import pickle
from itertools import product

import numpy as np

import lsst.utils.tests
import lsst.afw.image.testUtils
from lsst.geom import Point2D, Box2D
from lsst.pex.exceptions import DomainError

from pfs.datamodel import CalibIdentity
from pfs.drp.stella.synthetic import SyntheticConfig, makeSyntheticDetectorMap
from pfs.drp.stella import DetectorMap, PolynomialDistortion, BSpline2D, BSplineDistortion
from pfs.drp.stella import LayeredDetectorMap, SplinedDetectorMap
from pfs.drp.stella import ReferenceLineStatus
from pfs.drp.stella import FiberProfile, FiberProfileSet
from pfs.drp.stella import SpectrumSet
from pfs.drp.stella.arcLine import ArcLine, ArcLineSet
from pfs.drp.stella.fitDetectorMap import FitDetectorMapTask
from pfs.drp.stella.fitDetectorCorrection import FitDetectorCorrectionTask
from pfs.drp.stella.tests.utils import runTests, methodParameters
from pfs.drp.stella.referenceLine import ReferenceLineSource
from pfs.drp.stella.OpticalModel import SlitModel, OpticsModel, DetectorModel
from pfs.drp.stella.OpticalModelDetectorMapContinued import OpticalModelDetectorMap
from pfs.drp.stella.math import makeAffineTransform, getAffineParameters

display = None


class OpticalModelDetectorMapTestCase(lsst.utils.tests.TestCase):
    def setUp(self):
        """Construct a ``SplinedDetectorMap`` to play with"""
        self.synthConfig = SyntheticConfig()
        self.minWl = 650.0
        self.maxWl = 950.0
        self.base = makeSyntheticDetectorMap(self.synthConfig, self.minWl, self.maxWl)
        self.metadata = 123456
        self.darkTime = 12345.6

    def makeOpticalModelDetectorMap(self, likeBase: bool) -> OpticalModelDetectorMap:
        """Construct a `OpticalModelDetectorMap`

        Parameters
        ----------
        likeBase : `bool`
            Should the output have similar positions as the ``self.base``
            `SplinedDetectorMap`? This allows the use of ``assertPositions``,
            but the internal values are not random. Use ``True`` if you want to
            check calculations; use ``False`` if you want to check persistence.

        Returns
        -------
        detMap : `pfs.drp.stella.OpticalModelDetectorMap`
            `OpticalModelDetectorMap` to be used in tests.
        """
        base = self.base.clone()

        if likeBase:
            slit = SlitModel(base)
            optics = OpticsModel(base)
            detector = DetectorModel(base.bbox)
        else:
            rng = np.random.RandomState(54321)
            distortionOrder = 3
            numCoeffs = PolynomialDistortion.getNumDistortionForOrder(distortionOrder)

            slitBox = Box2D(
                Point2D(base.fiberId.min(), base.getWavelength(base.fiberId[len(base)//2]).min()),
                Point2D(base.fiberId.max(), base.getWavelength(base.fiberId[len(base)//2]).max()),
            )
            fiberPitch = 12.345
            fiberCenter = np.median(base.fiberId)
            wavelengthDispersion = 0.56789
            wavelengthCenter = 0.5*(self.minWl + self.maxWl)
            spatialOffsets = rng.uniform(size=base.getNumFibers())
            spectralOffsets = rng.uniform(size=base.getNumFibers())
            slitDistortion = PolynomialDistortion(
                distortionOrder, slitBox, rng.uniform(size=numCoeffs), rng.uniform(size=numCoeffs)
            )
            slit = SlitModel(
                base.fiberId,
                fiberPitch,
                fiberCenter,
                wavelengthDispersion,
                wavelengthCenter,
                spatialOffsets,
                spectralOffsets,
                [slitDistortion],
            )

            opticsDistortion = PolynomialDistortion(
                distortionOrder, slitBox, rng.uniform(size=numCoeffs), rng.uniform(size=numCoeffs)
            )
            optics = OpticsModel(base, [opticsDistortion])

            rightCcd = makeAffineTransform(rng.uniform(size=6))
            bbox = base.bbox
            xCenter = bbox.getCenterX()
            order = 3

            def makeKnots(low, high, num):
                return np.concatenate([[low]*order, np.linspace(low, high, num), [high]*order])

            yKnots = makeKnots(bbox.getMinY(), bbox.getMaxY(), 5)
            xSplines = []
            for low, high in ((bbox.getMinX(), xCenter), (xCenter, bbox.getMaxX())):
                xKnots = makeKnots(low, high, 4)
                coeff = rng.normal(0.0, 0.01, size=(len(xKnots) - order - 1, len(yKnots) - order - 1))
                xSplines.append(BSpline2D(order, xKnots, yKnots, coeff))
            detectorDistortion = BSplineDistortion(
                np.array([xCenter]), xSplines, [BSpline2D(order), BSpline2D(order)]
            )
            detector = DetectorModel(base.bbox, rightCcd, [detectorDistortion])

        visitInfo = lsst.afw.image.VisitInfo(darkTime=self.darkTime)
        metadata = lsst.daf.base.PropertyList()
        metadata.set("METADATA", self.metadata)

        return OpticalModelDetectorMap(slit, optics, detector, visitInfo, metadata)

    def assertPositions(self, detMap: OpticalModelDetectorMap):
        """Check that the detectorMap reproduces the results of base"""
        for fiberId in self.base.getFiberId():
            self.assertFloatsAlmostEqual(detMap.getXCenter(fiberId), self.base.getXCenter(fiberId),
                                         atol=1.0e-3)
            self.assertFloatsAlmostEqual(detMap.getWavelength(fiberId), self.base.getWavelength(fiberId),
                                         atol=5.0e-4)

        # Metadata: we only care that what we planted is there;
        # there may be other stuff that we don't care about.
        self.assertTrue(detMap.getMetadata() is not None)
        self.assertTrue(detMap.metadata is not None)
        self.assertIn("METADATA", detMap.metadata.names())
        self.assertEqual(detMap.metadata.get("METADATA"), self.metadata)
        # VisitInfo: only checking one element, assuming the rest are protected by afw unit tests
        self.assertTrue(detMap.visitInfo is not None)
        self.assertTrue(detMap.getVisitInfo() is not None)
        self.assertEqual(detMap.visitInfo.getDarkTime(), self.darkTime)

    def assertDistortionsEqual(self, lhs, rhs):
        """Assert that the distortions are the same"""
        self.assertEqual(len(lhs), len(rhs))
        for ll, rr in zip(lhs, rhs):
            self.assertEqual(type(ll), type(rr))
            if isinstance(ll, BSplineDistortion):
                self.assertFloatsEqual(ll.getXBoundaries(), rr.getXBoundaries())
                for lSpline, rSpline in zip(ll.getXSplines() + ll.getYSplines(),
                                            rr.getXSplines() + rr.getYSplines()):
                    self.assertEqual(lSpline.isEmpty(), rSpline.isEmpty())
                    self.assertFloatsEqual(lSpline.getXKnots(), rSpline.getXKnots())
                    self.assertFloatsEqual(lSpline.getYKnots(), rSpline.getYKnots())
                    self.assertFloatsEqual(lSpline.getCoefficients(), rSpline.getCoefficients())
                continue
            self.assertTrue(isinstance(ll, PolynomialDistortion))
            self.assertFloatsEqual(ll.getXCoefficients(), rr.getXCoefficients())
            self.assertFloatsEqual(ll.getYCoefficients(), rr.getYCoefficients())

    def assertOpticalModelDetectorMapsEqual(self, lhs, rhs):
        """Assert that the ``OpticalModelDetectorMap``s are the same"""
        self.assertFloatsEqual(lhs.fiberId, rhs.fiberId)

        # Slit model
        self.assertFloatsEqual(lhs.slitModel.getFiberId(), rhs.slitModel.getFiberId())
        self.assertFloatsEqual(lhs.slitModel.getFiberPitch(), rhs.slitModel.getFiberPitch())
        self.assertFloatsEqual(
            lhs.slitModel.getWavelengthDispersion(), rhs.slitModel.getWavelengthDispersion()
        )
        self.assertFloatsEqual(lhs.slitModel.getSpatialOffsets(), rhs.slitModel.getSpatialOffsets())
        self.assertFloatsEqual(lhs.slitModel.getSpectralOffsets(), rhs.slitModel.getSpectralOffsets())
        self.assertDistortionsEqual(lhs.slitModel.getDistortions(), rhs.slitModel.getDistortions())

        # Optics model
        self.assertFloatsEqual(lhs.opticsModel.getSpatial(), rhs.opticsModel.getSpatial())
        self.assertFloatsEqual(lhs.opticsModel.getSpectral(), rhs.opticsModel.getSpectral())
        self.assertFloatsEqual(lhs.opticsModel.getX(), rhs.opticsModel.getX())
        self.assertFloatsEqual(lhs.opticsModel.getY(), rhs.opticsModel.getY())
        self.assertDistortionsEqual(lhs.opticsModel.getDistortions(), rhs.opticsModel.getDistortions())

        # Detector model
        self.assertEqual(lhs.detectorModel.getBBox(), rhs.detectorModel.getBBox())
        self.assertEqual(lhs.detectorModel.getIsDivided(), rhs.detectorModel.getIsDivided())
        self.assertFloatsEqual(
            getAffineParameters(lhs.detectorModel.getRightCcd()),
            getAffineParameters(rhs.detectorModel.getRightCcd()),
        )
        self.assertDistortionsEqual(lhs.detectorModel.getDistortions(), rhs.detectorModel.getDistortions())

        # Metadata
        for name in lhs.metadata.names():
            self.assertEqual(lhs.metadata.get(name), rhs.metadata.get(name))

        # VisitInfo: only checking one element, assuming the rest are protected by afw unit tests
        self.assertEqual(lhs.visitInfo.getDarkTime(), rhs.visitInfo.getDarkTime())

    def testBasic(self):
        """Test basic functionality"""
        detMap = self.makeOpticalModelDetectorMap(True)
        self.assertPositions(detMap)

        if display is not None:
            from pfs.drp.stella.synthetic import makeSyntheticFlat
            from lsst.afw.display import Display
            disp = Display(frame=1, backend=display)
            disp.mtv(makeSyntheticFlat(self.synthConfig))
            detMap.display(disp)

    def testSlitOffsets(self):
        """Test different value for one of the slit offsets"""
        self.synthConfig.slope = 0.0  # Straighten the traces to avoid coupling x,y offsets
        detMap = self.makeOpticalModelDetectorMap(True)

        value = 0.54321
        spatial = detMap.getSpatialOffsets()
        spectral = detMap.getSpectralOffsets()
        spatial += value
        spectral -= value

        # Changing the array should not have changed the actual values
        self.assertFloatsEqual(detMap.getSpatialOffsets(), 0)
        self.assertFloatsEqual(detMap.getSpectralOffsets(), 0)

        detMap.setSlitOffsets(spatial, spectral)

        # Now the values should have changed
        self.assertFloatsEqual(detMap.getSpatialOffsets(), value)
        self.assertFloatsEqual(detMap.getSpectralOffsets(), -value)

    @methodParameters(flipX=(False, True))
    def testFromLayered(self, flipX):
        """Test conversion of a LayeredDetectorMap with slit offsets

        The fiberPitch of the base can be negative, which affects how the
        slit offsets are applied.

        Parameters
        ----------
        flipX : `bool`
            Make the fiberPitch negative (fiberId decreases with x)?
        """
        config = self.synthConfig
        width, height = config.dims
        knots = np.arange(height, dtype=float)
        xCenter = []
        wavelength = []
        for ii in range(config.numFibers):
            xx = (config.traceCenters[ii] + config.traceOffset).astype(float)
            xCenter.append(width - 1 - xx if flipX else xx)
            wavelength.append(np.linspace(self.minWl, self.maxWl, height, dtype=float))
        numFibers = config.numFibers
        base = SplinedDetectorMap(
            self.base.bbox, config.fiberId, [knots]*numFibers, xCenter, [knots]*numFibers, wavelength
        )

        rng = np.random.RandomState(12345)
        spatial = rng.uniform(-0.5, 0.5, size=numFibers)
        spectral = rng.uniform(-0.5, 0.5, size=numFibers)
        distortion = PolynomialDistortion(1, Box2D(base.bbox), np.zeros(3), np.zeros(3))
        layered = LayeredDetectorMap(
            base.bbox, spatial, spectral, base, [distortion], False, np.zeros(6, dtype=float)
        )
        converted = OpticalModelDetectorMap.fromDetectorMap(layered)

        wavelength = np.linspace(self.minWl + 50, self.maxWl - 50, 7)
        for fiberId in config.fiberId:
            self.assertFloatsAlmostEqual(
                converted.findPoint(fiberId, wavelength),
                layered.findPoint(fiberId, wavelength),
                atol=1.0e-3,
            )

    def testFromSplinedWithSlitOffsets(self):
        """Test conversion of a SplinedDetectorMap with slit offsets

        The offsets are folded into the splines (as for the bootstrap
        detectorMap, which has a spectral offset).
        """
        splined = self.base.clone()
        numFibers = len(splined)
        rng = np.random.RandomState(12345)
        spatial = rng.uniform(-0.5, 0.5, size=numFibers)
        spectral = rng.uniform(-10.0, 10.0, size=numFibers)
        splined.setSlitOffsets(spatial, spectral)
        converted = OpticalModelDetectorMap.fromDetectorMap(splined)
        unshifted = OpticalModelDetectorMap.fromDetectorMap(self.base)

        wavelength = np.linspace(self.minWl + 50, self.maxWl - 50, 7)
        row = np.linspace(50, splined.bbox.getHeight() - 50, 7)
        for fiberId in splined.fiberId:
            self.assertFloatsAlmostEqual(
                converted.findPoint(fiberId, wavelength), splined.findPoint(fiberId, wavelength), atol=1.0e-3
            )
            self.assertFloatsAlmostEqual(
                converted.getXCenter(fiberId, row), splined.getXCenter(fiberId, row), atol=1.0e-3
            )
            # Make sure the offsets made a difference
            self.assertFalse(
                np.allclose(
                    converted.findPoint(fiberId, wavelength), unshifted.findPoint(fiberId, wavelength)
                )
            )

    def testSlitOffsetsAfterClone(self):
        """Test the slit offsets after cloning

        Cloning the detectorMap should clone the slit offsets too; PIPE2D-1394.
        """
        change = 1.2345
        original = self.makeOpticalModelDetectorMap(True)
        spatial = original.getSpatialOffsets().copy()
        spectral = original.getSpectralOffsets().copy()
        fiberId = original.fiberId[original.getNumFibers()//2]
        row = 0.5*original.bbox.getHeight()
        xCenter = original.getXCenter(fiberId, row)

        clone = original.clone()
        self.assertFloatsEqual(clone.getSpatialOffsets(), spatial)
        self.assertFloatsEqual(clone.getSpectralOffsets(), spectral)

        # Change the slit offsets in the original, and they should change
        original.setSlitOffsets(spatial + change, spectral - change)
        self.assertFloatsEqual(original.getSpatialOffsets(), spatial + change)
        self.assertFloatsEqual(original.getSpectralOffsets(), spectral - change)
        self.assertNotEqual(original.getXCenter(fiberId, row), xCenter)

        # The slit offsets in the clone should NOT have changed
        self.assertFloatsEqual(clone.getSpatialOffsets(), spatial)
        self.assertFloatsEqual(clone.getSpectralOffsets(), spectral)
        self.assertFloatsEqual(clone.getXCenter(fiberId, row), xCenter)

    def testFinds(self):
        """Test the various ``find*`` methods

        We throw down a random array of points on the image, run the
        ``find*`` methods and check that the answers are consistent.
        """
        num = 1000
        detMap = self.makeOpticalModelDetectorMap(True)
        indices = np.arange(0, detMap.bbox.getHeight())
        xCenter = np.array([detMap.getXCenter(ff) for ff in detMap.fiberId])
        numFibers = len(detMap)
        rng = np.random.RandomState(54321)
        for ii, (xx, yy) in enumerate(zip(rng.uniform(0, detMap.bbox.getWidth() - 1, size=num),
                                          rng.uniform(0, detMap.bbox.getHeight() - 1, size=num))):
            fiberId = detMap.findFiberId(lsst.geom.Point2D(xx, yy))

            cols = np.arange(numFibers, dtype=int)
            rows = (yy + 0.5).astype(int)
            distances = [np.abs(xCenter[cc][rows] - xx) for cc in cols]
            closestIndex = np.argmin(distances)
            first, second = np.partition(distances, 1)[0:2]  # Two smallest values
            if np.fabs(first - second) < 1.0e-2:
                # We're right on the threshold, and the code could be forgiven for choosing a different
                # index than we did (e.g., spline vs linear interpolation); but that choice has large
                # consequences on the rest of the tests below, so skip this one.
                continue
            self.assertEqual(fiberId, detMap.fiberId[closestIndex])

            wavelength = detMap.findWavelength(fiberId, yy)
            wavelengthExpect = np.interp(yy, indices, detMap.getWavelength(fiberId))
            self.assertFloatsAlmostEqual(wavelength, wavelengthExpect, atol=1.0e-3)

            point = detMap.findPoint(fiberId, wavelength)
            self.assertFloatsAlmostEqual(point.getY(), yy, atol=1.0e-3)

    def testReadWriteFits(self):
        """Test reading and writing to/from FITS"""
        detMap = self.makeOpticalModelDetectorMap(False)
        with lsst.utils.tests.getTempFilePath(".fits") as filename:
            detMap.writeFits(filename)
            copy = OpticalModelDetectorMap.readFits(filename)
            self.assertOpticalModelDetectorMapsEqual(detMap, copy)
        # Read with parent class
        with lsst.utils.tests.getTempFilePath(".fits") as filename:
            detMap.writeFits(filename)
            copy = DetectorMap.readFits(filename)
            self.assertOpticalModelDetectorMapsEqual(detMap, copy)

    def testPickle(self):
        """Test round-trip pickle"""
        detMap = self.makeOpticalModelDetectorMap(False)
        copy = pickle.loads(pickle.dumps(detMap))
        self.assertOpticalModelDetectorMapsEqual(detMap, copy)

    def makeBumpLines(
        self,
        base: DetectorMap,
        fiberId: np.ndarray,
        bumpCenter: Point2D,
        amplitude: float = 0.05,
        sigma: float = 60.0,
        yStretch: float = 0.0,
        xShear: float = 0.0,
        rightShift: float = 0.0,
    ) -> ArcLineSet:
        """Make trace and line measurements with a bump in the trace positions

        The measurements are those of the ``base``, displaced by a stretch in
        y and a shear in x (both of which vary along the traces, so they can't
        be absorbed by slit offsets), with an additional ``rightShift`` in x
        for the right half of the detector. A Gaussian bump, fixed on the
        detector, is added to the x position of the traces. Measurements that
        land off the detector are dropped, as are fibers that would land on
        both halves of a divided detector.

        Parameters
        ----------
        base : `pfs.drp.stella.DetectorMap`
            DetectorMap from which to generate measurements.
        fiberId : `numpy.ndarray` of `int`
            Fiber identifiers.
        bumpCenter : `lsst.geom.Point2D`
            Center of the bump on the detector (pixels).
        amplitude : `float`
            Amplitude of the bump (pixels).
        sigma : `float`
            Gaussian sigma of the bump (pixels).
        yStretch : `float`
            Fractional stretch in y of the measurements relative to the
            ``base``, about the bottom of the detector.
        xShear : `float`
            Shift in x of the measurements per pixel in y (pixels/pixel).
        rightShift : `float`
            Additional shift in x for measurements landing on the right half
            of the detector (pixels). Should be non-negative, so the halves
            don't overlap.

        Returns
        -------
        lines : `pfs.drp.stella.ArcLineSet`
            Trace and line measurements. The traces have description
            ``Trace``, and their true positions (with the bump) are in ``x``.
        """
        bbox = base.bbox
        xMiddle = 0.5*(bbox.getMinX() + bbox.getMaxX())

        def bump(xx, yy):
            return amplitude*np.exp(
                -0.5*((xx - bumpCenter.getX())**2 + (yy - bumpCenter.getY())**2)/sigma**2
            )

        baseRows = np.arange(bbox.getMinY(), bbox.getMaxY(), dtype=float)
        columns = dict(fiberId=[], wavelength=[], x=[], y=[], description=[])
        for ff in fiberId:
            fiberArray = np.full(baseRows.size, ff, dtype=np.int32)
            xMeas = base.getXCenter(fiberArray, baseRows) + xShear*baseRows
            yMeas = baseRows*(1.0 + yStretch)
            # The right CCD is displaced relative to the left; which CCD the light falls on depends on
            # where it lands. This simple simulation doesn't handle a fiber that falls on both.
            onRight = xMeas > xMiddle
            if rightShift != 0.0 and np.any(onRight) and not np.all(onRight):
                continue
            xMeas = np.where(onRight, xMeas + rightShift, xMeas)
            wavelength = base.findWavelength(fiberArray, baseRows)
            onDetector = (xMeas >= bbox.getMinX()) & (xMeas <= bbox.getMaxX())
            onDetector &= (yMeas >= bbox.getMinY()) & (yMeas <= bbox.getMaxY())
            fiberArray = fiberArray[onDetector]
            xMeas = xMeas[onDetector]
            yMeas = yMeas[onDetector]
            wavelength = wavelength[onDetector]
            # Traces, with the bump
            columns["fiberId"].append(fiberArray)
            columns["wavelength"].append(wavelength)
            columns["x"].append(xMeas + bump(xMeas, yMeas))
            columns["y"].append(yMeas)
            columns["description"].append(np.full(yMeas.size, "Trace"))
            # Arc lines, to constrain the wavelengths
            columns["fiberId"].append(fiberArray[::50])
            columns["wavelength"].append(wavelength[::50])
            columns["x"].append(xMeas[::50])
            columns["y"].append(yMeas[::50])
            columns["description"].append(np.full(yMeas[::50].size, "Fake"))
        columns = {key: np.concatenate(value) for key, value in columns.items()}
        num = columns["fiberId"].size
        return ArcLineSet.fromColumns(
            **columns,
            xErr=np.full(num, 0.01),
            yErr=np.full(num, 0.01),
            xx=np.full(num, np.nan),
            yy=np.full(num, np.nan),
            xy=np.full(num, np.nan),
            flux=np.full(num, 1000.0),
            fluxErr=np.full(num, 1.0),
            fluxNorm=np.full(num, np.nan),
            flag=np.zeros(num, dtype=bool),
            status=np.full(num, int(ReferenceLineStatus.GOOD)),
            transition=np.full(num, "UNKNOWN"),
            source=np.full(num, int(ReferenceLineSource.NONE)),
        )

    def fitWithDetectorCorrection(
        self, base: DetectorMap, lines: ArcLineSet, arm: str, doDetectorCorrection: bool = True
    ) -> OpticalModelDetectorMap:
        """Fit a detectorMap to measurements, with the detector correction

        Parameters
        ----------
        base : `pfs.drp.stella.DetectorMap`
            Base detectorMap.
        lines : `pfs.drp.stella.ArcLineSet`
            Measurements. The ``status`` is updated by the fit.
        arm : `str`
            Spectrograph arm; affects behaviour of `FitDetectorMapTask` (``r``
            uses a divided detector, ``n`` doesn't).
        doDetectorCorrection : `bool`
            Fit the detector correction?

        Returns
        -------
        detMap : `pfs.drp.stella.OpticalModelDetectorMap`
            Fitted detectorMap.
        """
        config = FitDetectorMapTask.ConfigClass()
        config.order = 1
        config.doSlitOffsets = True
        config.doDetectorCorrection = doDetectorCorrection
        config.exclusionRadius = 1.0  # Lots of close lines, but no real fear of confusion
        config.reserveFraction = 0.0
        task = FitDetectorMapTask(name="fitDetectorMap", config=config)
        dataId = dict(visit=12345, arm=arm, spectrograph=1)
        return task.run(dataId, base.bbox, lines, base.visitInfo, base=base).detectorMap

    @methodParameters(arm=("r", "n"))
    def testFitDetectorCorrection(self, arm):
        """Test FitDetectorMapTask with doDetectorCorrection

        We plant a bump in the trace positions, which can't be fit by the
        low-order distortion and slit offsets, and check that the detector
        correction recovers it.

        Parameters
        ----------
        arm : `str`
            Spectrograph arm; affects behaviour of `FitDetectorMapTask` (``r``
            uses a divided detector, ``n`` doesn't).
        """
        synthConfig = SyntheticConfig()
        synthConfig.separation = 8.0  # Dense enough to constrain the correction
        base = makeSyntheticDetectorMap(synthConfig, self.minWl, self.maxWl)
        bbox = base.bbox
        amplitude = 0.05
        center = Point2D(0.25*bbox.getWidth(), 0.5*bbox.getHeight())
        lines = self.makeBumpLines(base, synthConfig.fiberId, center, amplitude=amplitude)
        isTrace = lines.description == "Trace"
        truth = lines.x[isTrace]

        for doDetectorCorrection in (False, True):
            with self.subTest(doDetectorCorrection=doDetectorCorrection):
                detMap = self.fitWithDetectorCorrection(base, lines.copy(), arm, doDetectorCorrection)
                model = detMap.getXCenter(lines.fiberId[isTrace], lines.y[isTrace].astype(float))
                residual = truth - model
                distortions = detMap.detectorModel.getDistortions()
                if doDetectorCorrection:
                    self.assertEqual(len(distortions), 1)
                    self.assertIsInstance(distortions[0], BSplineDistortion)
                    self.assertTrue(all(ss.isEmpty() for ss in distortions[0].getYSplines()))
                    self.assertLess(np.sqrt(np.mean(residual**2)), 2.0e-3)
                    self.assertLess(np.max(np.abs(residual)), 0.01)
                    # The correction survives persistence
                    copy = pickle.loads(pickle.dumps(detMap))
                    self.assertFloatsAlmostEqual(
                        copy.getXCenter(lines.fiberId[isTrace], lines.y[isTrace].astype(float)),
                        model,
                        atol=1.0e-6,
                    )
                else:
                    self.assertEqual(len(distortions), 0)
                    self.assertGreater(np.nanmax(np.abs(residual)), 0.5*amplitude)

    @methodParameters(
        arm=("r", "r", "n"),
        bumpFraction=(0.25, 0.75, 0.75),
    )
    def testFitDetectorCorrectionDisplaced(self, arm, bumpFraction):
        """Test the detector correction when the base is far from the data

        In real data, the base detectorMap can be tens of pixels from the
        measured positions until the distortion is fit (and further on the
        right CCD), and the difference varies along the traces. The traces in
        a large bump must not be rejected from the fit, and the correction
        must recover the bump.

        Parameters
        ----------
        arm : `str`
            Spectrograph arm; affects behaviour of `FitDetectorMapTask` (``r``
            uses a divided detector, ``n`` doesn't).
        bumpFraction : `float`
            Position of the bump across the detector, as a fraction of the
            width: 0.25 is on the left CCD, and 0.75 on the right CCD (for a
            divided detector).
        """
        synthConfig = SyntheticConfig()
        synthConfig.separation = 8.0  # Dense enough to constrain the correction
        base = makeSyntheticDetectorMap(synthConfig, self.minWl, self.maxWl)
        bbox = base.bbox
        sigma = 60.0
        # The stretch and shear vary along the traces, so the slit offsets can't absorb them, except for
        # their mean along each trace. With the bump near the bottom of the detector, the base is about 35
        # pixels from the measurements there.
        center = Point2D(bumpFraction*bbox.getWidth(), 0.15*bbox.getHeight())
        lines = self.makeBumpLines(
            base,
            synthConfig.fiberId,
            center,
            amplitude=0.15,  # Typical of the larger bumps in real data
            sigma=sigma,
            yStretch=0.05,
            xShear=0.002,
            rightShift=10.0 if arm == "r" else 0.0,
        )
        detMap = self.fitWithDetectorCorrection(base, lines, arm)

        isTrace = lines.description == "Trace"
        used = (lines.status & ReferenceLineStatus.DETECTORMAP_USED) != 0
        nearBump = isTrace & (np.hypot(lines.x - center.getX(), lines.y - center.getY()) < sigma)
        self.assertGreater(nearBump.sum(), 100)
        self.assertGreater(used[nearBump].mean(), 0.95)

        residual = lines.x - detMap.getXCenter(lines.fiberId, lines.y.astype(float))
        self.assertTrue(np.all(np.isfinite(residual[isTrace])))
        self.assertLess(np.sqrt(np.mean(residual[nearBump]**2)), 5.0e-3)
        self.assertLess(np.max(np.abs(residual[isTrace])), 0.01)
        self.assertLess(np.sqrt(np.mean(residual[isTrace]**2)), 2.0e-3)

    def testBaseResidualsWithDetectorCorrection(self):
        """Test that calculateBaseResiduals applies the detector correction
        at the measured positions

        The detector correction is in the pixel frame, so it must be evaluated
        where the light lands, not where the base puts it. We generate
        measurements from a detectorMap that is far (40 pixels in y) from the
        base, but has the same detector correction. The residuals should be
        the difference between the two detectorMaps without the correction.
        """
        synthConfig = SyntheticConfig()
        synthConfig.separation = 8.0
        base = OpticalModelDetectorMap.fromDetectorMap(
            makeSyntheticDetectorMap(synthConfig, self.minWl, self.maxWl)
        )
        bbox = base.bbox
        task = FitDetectorMapTask()

        # A correction with a bump, fit to the traces of the base
        center = Point2D(0.75*bbox.getWidth(), 0.5*bbox.getHeight())
        rows = np.arange(bbox.getMinY(), bbox.getMaxY(), 4, dtype=float)
        fiberId = np.repeat(base.fiberId, rows.size).astype(np.int32)
        yy = np.tile(rows, len(base))
        xx = base.getXCenter(fiberId, yy)
        dx = 0.15*np.exp(-0.5*((xx - center.getX())**2 + (yy - center.getY())**2)/60.0**2)
        correction = FitDetectorCorrectionTask().run(bbox, False, fiberId, xx, yy, dx)
        self.assertGreater(np.max(np.abs(correction(xx, yy)[:, 0])), 0.1)

        baseWithCorrection = task.setDetectorDistortions(base, [correction])
        spatialOffsets = np.full(len(base), 0.5)
        spectralOffsets = np.full(len(base), 40.0)
        truthNoCorrection = OpticalModelDetectorMap.fromDetectorMap(base)
        truthNoCorrection.setSlitOffsets(spatialOffsets, spectralOffsets)
        truth = task.setDetectorDistortions(truthNoCorrection, [correction])

        # Measurements from the truth: traces and lines at the same fiberId,wavelength
        wavelength = base.findWavelength(fiberId, yy)
        points = truth.findPoint(fiberId, wavelength)
        select = np.all(np.isfinite(points), axis=1)
        self.assertGreater(np.median(points[select, 1] - yy[select]), 35.0)  # Far from the base
        num = select.sum()
        description = np.where(np.arange(num) % 10 == 0, "Fake", "Trace")
        lines = ArcLineSet.fromColumns(
            fiberId=fiberId[select],
            wavelength=wavelength[select],
            x=points[select, 0],
            y=points[select, 1],
            xErr=np.full(num, 0.01),
            yErr=np.full(num, 0.01),
            xx=np.full(num, np.nan),
            yy=np.full(num, np.nan),
            xy=np.full(num, np.nan),
            flux=np.full(num, 1000.0),
            fluxErr=np.full(num, 1.0),
            fluxNorm=np.full(num, np.nan),
            flag=np.zeros(num, dtype=bool),
            status=np.full(num, int(ReferenceLineStatus.GOOD)),
            description=description,
            transition=np.full(num, "UNKNOWN"),
            source=np.full(num, int(ReferenceLineSource.NONE)),
        )

        residuals = task.calculateBaseResiduals(baseWithCorrection, lines)
        expected = (
            truthNoCorrection.findPoint(lines.fiberId, lines.wavelength)
            - base.findPoint(lines.fiberId, lines.wavelength)
        )
        # Measured positions are stored as float32; the correction is up to 0.15 pixels
        self.assertFloatsAlmostEqual(residuals.x, expected[:, 0], atol=1.0e-4)
        self.assertFloatsAlmostEqual(residuals.y, expected[:, 1], atol=1.0e-4)
        # The measured positions are recorded unchanged
        self.assertFloatsAlmostEqual(residuals.xOrig, lines.x, atol=0.0)
        self.assertFloatsAlmostEqual(residuals.yOrig, lines.y, atol=0.0)

    @methodParameters(arm=("r", "m"))
    def testFit(self, arm):
        """Test FitDetectorMapTask

        Parameters
        ----------
        arm : `str`
            Spectrograph arm; affects behaviour of
            `FitDetectorMapTask`.
        """
        flux = 1000.0
        fluxErr = 1.0
        bbox = self.base.bbox
        lines = []
        for ff in self.synthConfig.fiberId:
            for yy in range(bbox.getMinY(), bbox.getMaxY()):
                lines.append(ArcLine(
                    ff, self.base.getWavelength(ff, yy),
                    self.base.getXCenter(ff, yy), float(yy),
                    0.01, 0.01,
                    np.nan, np.nan, np.nan,
                    flux, fluxErr,
                    np.nan,
                    False,
                    ReferenceLineStatus.GOOD,
                    "Fake",
                    None,
                    ReferenceLineSource.NONE,
                ))
        lines = ArcLineSet.fromRows(lines)
        config = FitDetectorMapTask.ConfigClass()
        config.order = 1
        config.doSlitOffsets = True
        config.exclusionRadius = 1.0  # We've got a lot of close lines, but no real fear of confusion
        task = FitDetectorMapTask(name="fitDetectorMap", config=config)
        task.log.setLevel(task.log.DEBUG)
        dataId = dict(visit=12345, arm=arm, spectrograph=1)
        detMap = task.run(dataId, bbox, lines, self.base.visitInfo, base=self.base).detectorMap
        self.assertEqual(len(detMap.opticsModel.distortions), 1)
        self.assertFloatsAlmostEqual(detMap.opticsModel.distortions[0].getCoefficients(), 0.0, atol=2.0e-7)
        self.assertFloatsAlmostEqual(detMap.getSpatialOffsets(), 0.0, atol=1.0e-6)
        self.assertFloatsAlmostEqual(detMap.getSpectralOffsets(), 0.0, atol=1.0e-6)

    @methodParameters(arm=("r", "n"))
    def testFitSlopedWithYDistortion(self, arm):
        """Fit sloped traces and lines that need a y distortion

        The truth has a different wavelength solution (a stretch and shift in
        y), but the same traces. With sloped traces, a y distortion moves the
        lines along the traces, so mis-handling the coupling between x and y
        would leave a trace x residual of about the slope times the y
        distortion (here, up to about 0.05 * 7 = 0.35 pixels).

        Parameters
        ----------
        arm : `str`
            Spectrograph arm; affects behaviour of `FitDetectorMapTask` (``r``
            uses a divided detector, ``n`` doesn't).
        """
        synthConfig = SyntheticConfig()
        synthConfig.slope = 0.05
        base = makeSyntheticDetectorMap(synthConfig, self.minWl, self.maxWl)
        truth = makeSyntheticDetectorMap(synthConfig, self.minWl + 1.0, self.maxWl + 0.5)
        bbox = base.bbox
        rows = np.arange(bbox.getMinY() + 10, bbox.getMaxY() - 10, 5, dtype=float)
        lineWavelengths = np.linspace(self.minWl + 10, self.maxWl - 10, 40)
        columns = dict(fiberId=[], wavelength=[], x=[], y=[], description=[])
        for ff in synthConfig.fiberId:
            fiberId = np.full(rows.size, ff, dtype=np.int32)
            columns["fiberId"].append(fiberId)
            columns["wavelength"].append(truth.findWavelength(fiberId, rows))
            columns["x"].append(truth.getXCenter(fiberId, rows))
            columns["y"].append(rows)
            columns["description"].append(np.full(rows.size, "Trace"))
            fiberId = np.full(lineWavelengths.size, ff, dtype=np.int32)
            points = truth.findPoint(fiberId, lineWavelengths)
            columns["fiberId"].append(fiberId)
            columns["wavelength"].append(lineWavelengths)
            columns["x"].append(points[:, 0])
            columns["y"].append(points[:, 1])
            columns["description"].append(np.full(lineWavelengths.size, "Fake"))
        columns = {key: np.concatenate(value) for key, value in columns.items()}
        num = columns["fiberId"].size
        lines = ArcLineSet.fromColumns(
            **columns,
            xErr=np.full(num, 0.01),
            yErr=np.full(num, 0.01),
            xx=np.full(num, np.nan),
            yy=np.full(num, np.nan),
            xy=np.full(num, np.nan),
            flux=np.full(num, 1000.0),
            fluxErr=np.full(num, 1.0),
            fluxNorm=np.full(num, np.nan),
            flag=np.zeros(num, dtype=bool),
            status=np.full(num, int(ReferenceLineStatus.GOOD)),
            transition=np.full(num, "UNKNOWN"),
            source=np.full(num, int(ReferenceLineSource.NONE)),
        )
        # The y distortion is substantial, and the traces are sloped
        isTrace = lines.description == "Trace"
        isLine = ~isTrace
        baseY = base.findPoint(lines.fiberId[isLine], lines.wavelength[isLine])[:, 1]
        self.assertGreater(np.max(np.abs(lines.y[isLine] - baseY)), 5.0)

        config = FitDetectorMapTask.ConfigClass()
        config.order = 1
        config.doSlitOffsets = False
        config.doDetectorCorrection = False
        config.exclusionRadius = 1.0
        config.reserveFraction = 0.0
        task = FitDetectorMapTask(name="fitDetectorMap", config=config)
        dataId = dict(visit=12345, arm=arm, spectrograph=1)
        detMap = task.run(dataId, bbox, lines, base.visitInfo, base=base).detectorMap

        xTrace = detMap.getXCenter(lines.fiberId[isTrace], lines.y[isTrace].astype(float))
        # A point exactly on the boundary between the CCDs of a divided detector has no position
        finite = np.isfinite(xTrace)
        self.assertGreater(finite.mean(), 0.99)
        self.assertLess(np.max(np.abs(lines.x[isTrace][finite] - xTrace[finite])), 2.0e-3)
        points = detMap.findPoint(lines.fiberId[isLine], lines.wavelength[isLine])
        self.assertLess(np.max(np.abs(lines.x[isLine] - points[:, 0])), 2.0e-3)
        self.assertLess(np.max(np.abs(lines.y[isLine] - points[:, 1])), 2.0e-3)

    def testOutOfRange(self):
        """Test that inputs that are out-of-range produce NaNs"""
        detMap = self.makeOpticalModelDetectorMap(True)

        goodFiberId = (self.synthConfig.fiberId[0], self.synthConfig.fiberId[-1])
        goodWavelength = (self.minWl + 0.1, 0.5*(self.minWl + self.maxWl), self.maxWl - 0.1)
        badFiberId = (-1, 12345)
        badWavelength = (self.minWl - 5, self.maxWl + 5)

        for ff, wl in product(goodFiberId, goodWavelength):
            point = detMap.findPoint(ff, wl)
            self.assertTrue(np.all(np.isfinite(point)))
        for ff, wl in product(goodFiberId, badWavelength):
            point = detMap.findPoint(ff, wl)
            self.assertFalse(np.any(np.isfinite(point)))
        for ff, wl in product(badFiberId, goodWavelength):
            point = detMap.findPoint(ff, wl)
            self.assertFalse(np.any(np.isfinite(point)))
        for ff, wl in product(badFiberId, badWavelength):
            point = detMap.findPoint(ff, wl)
            self.assertFalse(np.any(np.isfinite(point)))

    def testFindFiberIdOutOfRange(self):
        """Test that findFiberId works with out-of-range input"""
        detMap = self.makeOpticalModelDetectorMap(True)
        self.assertRaises(DomainError, detMap.findFiberId, Point2D(6000, -20000))

    def testChipGapTraces(self):
        """Test that traces can go through chip gaps"""
        base = self.makeOpticalModelDetectorMap(True)
        rightCcd = makeAffineTransform(np.array([0, 0, 0, 0, -12.34, 0], dtype=float))
        detector = DetectorModel(base.bbox, rightCcd)
        detectorMap = OpticalModelDetectorMap(
            base.slitModel, base.opticsModel, detector, base.visitInfo, base.metadata
        )

        width = 3.21
        radius = 15
        oversample = 3.0
        profiles = FiberProfileSet(
            {
                fiberId: FiberProfile.makeGaussian(width, self.synthConfig.height, radius, oversample)
                for fiberId in self.synthConfig.fiberId
            },
            CalibIdentity(obsDate="2025-03-26", spectrograph=3, arm="r", visit0=12345),
        )

        spectra = SpectrumSet(self.synthConfig.numFibers, self.synthConfig.height)
        wavelength = np.linspace(self.minWl, self.maxWl, self.synthConfig.height)
        for ss, ff in zip(spectra, self.synthConfig.fiberId):
            ss.setFiberId(ff)
            ss.flux[:] = 1.0
            ss.variance[:] = 0.0
            ss.wavelength[:] = wavelength

        traces = profiles.makeFiberTracesFromDetectorMap(detectorMap)

        if False:
            image = spectra.makeImage(detectorMap.bbox, traces)
            display = lsst.afw.display.Display(frame=1)
            display.mtv(image)

        flux = [tt.getTrace().image.array.sum() for tt in traces]
        median = np.median(flux)

        # fiberId=41 disappears down the chip gap for some rows
        for ii, ff in enumerate(flux):
            if self.synthConfig.fiberId[ii] != 41:
                self.assertAlmostEqual(ff, median)
            else:
                self.assertLess(ff, 0.5*median)


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    runTests(globals())
