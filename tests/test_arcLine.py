import numpy as np

import lsst.utils.tests
import lsst.afw.geom

from pfs.drp.stella.arcLine import ArcLine, ArcLineSet
from pfs.drp.stella.tests import runTests
from pfs.drp.stella.referenceLine import ReferenceLineStatus
from pfs.drp.stella.referenceLine import ReferenceLineSource

display = None


class ArcLineTestCase(lsst.utils.tests.TestCase):
    """Test functionality of ArcLine, ArcLineSet"""
    def setUp(self):
        self.length = 128
        self.fiberId = np.arange(123, 456, 78, dtype=np.int32)

        self.wlMin = 600.0  # nm
        self.wlMax = 900.0  # nm
        scale = self.wlMax - self.wlMin

        self.x = np.random.uniform(size=self.fiberId.shape)*(self.length - 1)
        self.xErr = 0.01*np.random.uniform(size=self.fiberId.shape)
        self.y = np.random.uniform(size=self.fiberId.shape)*(self.length - 1)
        self.yErr = 0.01*np.random.uniform(size=self.fiberId.shape)
        self.xx = np.random.uniform(size=self.fiberId.shape)*(self.length - 1)
        self.yy = np.random.uniform(size=self.fiberId.shape)*(self.length - 1)
        self.xy = np.random.uniform(size=self.fiberId.shape)*(self.length - 1)
        self.wavelength = np.random.uniform(size=self.fiberId.shape)*scale + self.wlMin
        self.flux = 1000.0*np.random.uniform(size=self.fiberId.shape)
        self.fluxErr = 10.0*np.random.uniform(size=self.fiberId.shape)
        self.fluxNorm = 1000.0*np.random.uniform(size=self.fiberId.shape)
        self.flag = np.random.choice((True, False), size=self.fiberId.shape)
        self.status = np.full_like(self.fiberId, int(ReferenceLineStatus.GOOD), dtype=int)
        self.description = np.array([chr(ord("A") + ii) for ii in range(len(self.fiberId))])
        self.transition = np.array([str(ii) for ii in range(len(self.fiberId))])
        self.source = np.full_like(self.fiberId, int(ReferenceLineSource.NONE), dtype=int)

        self.lines = [ArcLine(*args) for args in zip(self.fiberId, self.wavelength,
                                                     self.x, self.y, self.xErr, self.yErr,
                                                     self.xx, self.yy, self.xy,
                                                     self.flux, self.fluxErr, self.fluxNorm,
                                                     self.flag, self.status, self.description,
                                                     self.transition, self.source)]

    def assertArcLineSet(self, lines, atol=0.0):
        """Check that the ArcLineSet is what we expect

        Parameters
        ----------
        lines : `pfs.drp.stella.arcLine.ArcLineSet`
            Arc line data.
        atol : `float`, optional
            Absolute tolerance.
        """
        self.assertEqual(len(lines), len(self.fiberId))
        self.assertFloatsEqual(lines.fiberId, self.fiberId)
        self.assertFloatsAlmostEqual(lines.wavelength, self.wavelength, atol=atol)
        self.assertFloatsAlmostEqual(lines.x, self.x, atol=atol, rtol=1e-6)
        self.assertFloatsAlmostEqual(lines.xErr, self.xErr, atol=atol, rtol=1e-6)
        self.assertFloatsAlmostEqual(lines.y, self.y, atol=atol, rtol=1e-6)
        self.assertFloatsAlmostEqual(lines.yErr, self.yErr, atol=atol, rtol=1e-6)
        self.assertFloatsAlmostEqual(lines.xx, self.xx, atol=atol, rtol=1e-6)
        self.assertFloatsAlmostEqual(lines.yy, self.yy, atol=atol, rtol=1e-6)
        self.assertFloatsAlmostEqual(lines.xy, self.xy, atol=atol, rtol=1e-6)
        self.assertFloatsAlmostEqual(lines.flux, self.flux, atol=atol, rtol=1e-6)
        self.assertFloatsAlmostEqual(lines.fluxErr, self.fluxErr, atol=atol, rtol=1e-6)
        self.assertFloatsAlmostEqual(lines.fluxNorm, self.fluxNorm, atol=atol, rtol=1e-6)
        self.assertTrue(np.all(lines.flag == self.flag))
        self.assertFloatsEqual(lines.status, self.status)
        self.assertListEqual(lines.description.tolist(), self.description.tolist())
        self.assertListEqual(lines.transition.tolist(), self.transition.tolist())
        self.assertFloatsEqual(lines.source, self.source)

    def testBasic(self):
        """Test basic functionality"""
        lines = ArcLineSet.fromRows(self.lines)
        self.assertArcLineSet(lines)

    def testExtend(self):
        """Test ArcLineSet.extend"""
        lines1 = ArcLineSet.fromRows(self.lines)
        self.assertArcLineSet(lines1)

        lines2 = ArcLineSet.empty()
        lines2 += lines1
        self.assertArcLineSet(lines2)

        lines3 = ArcLineSet.empty() + lines2
        self.assertArcLineSet(lines3)

    def testIteration(self):
        """Test iteration over ArcLineSet"""
        lines = ArcLineSet.fromRows(self.lines)
        for ii, ll in enumerate(lines):
            self.assertEqual(ll.fiberId, self.fiberId[ii])
            self.assertEqual(ll.wavelength, self.wavelength[ii])
            self.assertFloatsAlmostEqual(ll.x, self.x[ii], rtol=1.0e-6)
            self.assertFloatsAlmostEqual(ll.xErr, self.xErr[ii], rtol=1.0e-6)
            self.assertFloatsAlmostEqual(ll.y, self.y[ii], rtol=1.0e-6)
            self.assertFloatsAlmostEqual(ll.yErr, self.yErr[ii], rtol=1.0e-6)
            self.assertFloatsAlmostEqual(ll.xx, self.xx[ii], rtol=1.0e-6)
            self.assertFloatsAlmostEqual(ll.yy, self.yy[ii], rtol=1.0e-6)
            self.assertFloatsAlmostEqual(ll.xy, self.xy[ii], rtol=1.0e-6)
            self.assertFloatsAlmostEqual(ll.flux, self.flux[ii], rtol=1.0e-6)
            self.assertFloatsAlmostEqual(ll.fluxErr, self.fluxErr[ii], rtol=1.0e-6)
            self.assertEqual(ll.flag, self.flag[ii])
            self.assertEqual(ll.status, self.status[ii])
            self.assertEqual(ll.description, self.description[ii])
            self.assertEqual(ll.transition, self.transition[ii])
            self.assertEqual(ll.source, self.source[ii])

    def testPersistence(self):
        """Test persistence"""
        lines = ArcLineSet.fromRows(self.lines)
        with lsst.utils.tests.getTempFilePath(".fits") as filename:
            lines.writeFits(filename)
            copy = ArcLineSet.readFits(filename)
            self.assertArcLineSet(copy)

    def makeColumns(self, convertStrings):
        """Make columns for an ArcLineSet

        Parameters
        ----------
        convertStrings : callable
            Function to convert a `list` of `str` to the form to use for the
            string columns.

        Returns
        -------
        columns : `dict` [`str`: array_like]
            Columns of the ArcLineSet.
        """
        return dict(
            fiberId=self.fiberId,
            wavelength=self.wavelength,
            x=self.x,
            y=self.y,
            xErr=self.xErr,
            yErr=self.yErr,
            xx=self.xx,
            yy=self.yy,
            xy=self.xy,
            flux=self.flux,
            fluxErr=self.fluxErr,
            fluxNorm=self.fluxNorm,
            flag=self.flag,
            status=self.status,
            description=convertStrings(self.description.tolist()),
            transition=convertStrings(self.transition.tolist()),
            source=self.source,
        )

    def testFromColumnsStrings(self):
        """Test fromColumns with different kinds of string columns"""
        conversions = {
            "list": list,
            "unicode": np.array,
            "object": lambda values: np.array(values, dtype=object),
            "bytes": lambda values: np.array([vv.encode() for vv in values]),
            # As read from fixed-width FITS columns, which may be padded with spaces
            "chararray": lambda values: np.char.array([vv + "  " for vv in values]),
            "bytes chararray": lambda values: np.char.array([(vv + "  ").encode() for vv in values]),
        }
        for name, convert in conversions.items():
            with self.subTest(name):
                lines = ArcLineSet.fromColumns(**self.makeColumns(convert))
                self.assertArcLineSet(lines)
                self.assertEqual(lines.data["description"].dtype, object)

    def testReadFixedWidthStrings(self):
        """Test reading a file with fixed-width string columns

        Older files have the string columns stored as fixed-width strings in
        the main table, rather than in separate tables.
        """
        from astropy.io import fits

        lines = ArcLineSet.fromRows(self.lines)
        with lsst.utils.tests.getTempFilePath(".fits") as filename:
            lines.writeFits(filename)
            with fits.open(filename) as hduList:
                hdu = hduList["ARCLINES"]
                columns = []
                for col in hdu.columns:
                    if col.name in ("description", "transition"):
                        values = getattr(self, col.name)
                        width = max(len(vv) for vv in values)
                        columns.append(fits.Column(name=col.name, format=f"{width}A", array=values))
                    else:
                        array = hdu.data[col.name]
                        columns.append(fits.Column(name=col.name, format=col.format, array=array))
                table = fits.BinTableHDU.from_columns(columns, header=hdu.header, name="ARCLINES")
                fits.HDUList([hduList[0].copy(), table]).writeto(filename, overwrite=True)
            with fits.open(filename) as hduList:
                self.assertEqual(len(hduList), 2)  # No string tables
            copy = ArcLineSet.readFits(filename)
            self.assertArcLineSet(copy)


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()
    np.random.seed(12345)


if __name__ == "__main__":
    runTests(globals())
