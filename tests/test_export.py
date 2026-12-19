import os
import tempfile
from types import SimpleNamespace
from typing import Any, Dict, List

import lsst.utils.tests
from lsst.resources import ResourcePath

from pfs.drp.stella.export import (
    _SerialExecutor,
    getChunking,
    splitSpectra,
    transferFile,
    writeObject,
)
from pfs.drp.stella.tests.utils import runTests


class DummySpectrum:
    """A spectrum that writes its identity to a file"""

    def __init__(self, objId: int):
        self.objId = objId

    def getIdentity(self) -> Dict[str, Any]:
        return dict(objId=self.objId)

    def writeFits(self, filename: str):
        with open(filename, "w") as fd:
            fd.write(f"{self.objId}\n")


class FailingWriteable:
    """An object whose write fails partway through"""

    def writeFits(self, filename: str):
        with open(filename, "w") as fd:
            fd.write("partial")
        raise RuntimeError("Deliberate failure")


class DummyButler:
    """A butler that serves a container of spectra and its LSFs"""

    def __init__(self, numSpectra: int):
        self.spectra = {ii: DummySpectrum(ii) for ii in range(numSpectra)}
        self.lsf = {ii: DummySpectrum(ii) for ii in range(numSpectra)}

    def get(self, datasetType, dataId=None):
        return self.lsf if datasetType == "lsf" else self.spectra


class ExportTestCase(lsst.utils.tests.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.dirname = self.tempdir.name

    def tearDown(self):
        self.tempdir.cleanup()

    def listFiles(self) -> List[str]:
        """List all files under the temporary directory"""
        return sorted(
            os.path.relpath(os.path.join(root, ff), self.dirname)
            for root, _, files in os.walk(self.dirname)
            for ff in files
        )

    def testGetChunking(self):
        """Test the division of containers into chunks"""
        self.assertEqual(getChunking([], 4), [])
        # A single process, or nothing to go on: no splitting
        self.assertEqual(getChunking([10, 20, 30], 1), [1, 1, 1])
        self.assertEqual(getChunking([10, 20, 30], 0), [1, 1, 1])
        self.assertEqual(getChunking([0, 0, 0], 4), [1, 1, 1])
        # Plenty of containers of similar size: no splitting
        self.assertEqual(getChunking([100] * 32, 4), [1] * 32)
        # A single container is split between all processes, and no more
        self.assertEqual(getChunking([100], 4), [4])
        self.assertEqual(getChunking([100], 16), [16])
        # One dominant container is split, the small ones aren't
        chunking = getChunking([1000, 1, 1, 1], 4)
        self.assertEqual(chunking[0], 4)
        self.assertEqual(chunking[1:], [1, 1, 1])
        # Each chunk is no larger than the target size (unless capped)
        sizes = [500, 300, 200, 100, 50]
        processes = 8
        maxSize = sum(sizes) / (2 * processes)
        for size, numChunks in zip(sizes, getChunking(sizes, processes)):
            self.assertGreaterEqual(numChunks, 1)
            self.assertLessEqual(numChunks, processes)
            if numChunks < processes:
                self.assertLessEqual(size / numChunks, maxSize)

    def testSplitSpectraChunks(self):
        """Test that the chunks of a container cover each target exactly once"""
        numSpectra = 23
        butler = DummyButler(numSpectra)
        spectraRef = SimpleNamespace(dataId=None)
        for numChunks in (1, 2, 4, 5, 23, 30):
            with self.subTest(numChunks=numChunks):
                self.tearDown()
                self.setUp()
                spectrumTemplate = os.path.join(self.dirname, "spectra", "spectrum-%(objId)03d.fits")
                lsfTemplate = os.path.join(self.dirname, "lsf", "lsf-%(objId)03d.pickle")
                numWritten = [
                    splitSpectra(
                        butler, spectraRef, "lsf", spectrumTemplate, lsfTemplate, {}, False, chunk, numChunks
                    )
                    for chunk in range(numChunks)
                ]
                self.assertEqual(sum(numWritten), numSpectra)
                expect = sorted(
                    [f"spectra/spectrum-{ii:03d}.fits" for ii in range(numSpectra)]
                    + [f"lsf/lsf-{ii:03d}.pickle" for ii in range(numSpectra)]
                )
                self.assertEqual(self.listFiles(), expect)

    def testSerialExecutor(self):
        """Test that the serial executor runs immediately, and raises"""
        executor = _SerialExecutor()
        future = executor.submit(sum, [1, 2, 3])
        self.assertTrue(future.done())
        self.assertEqual(future.result(), 6)
        with self.assertRaises(ZeroDivisionError):
            executor.submit(lambda: 1 / 0)

    def testTransferFileClobber(self):
        """Test that transferFile respects clobber"""
        source = os.path.join(self.dirname, "source.txt")
        with open(source, "w") as fd:
            fd.write("new")
        target = os.path.join(self.dirname, "sub", "dir", "target.txt")

        # Creates the directory
        transferFile(ResourcePath(source), ResourcePath(target), "copy")
        with open(target) as fd:
            self.assertEqual(fd.read(), "new")

        with open(target, "w") as fd:
            fd.write("old")
        with self.assertLogs("pfs.drp.stella.export", level="WARNING"):
            transferFile(ResourcePath(source), ResourcePath(target), "copy", clobber=False)
        with open(target) as fd:
            self.assertEqual(fd.read(), "old")

        transferFile(ResourcePath(source), ResourcePath(target), "copy", clobber=True)
        with open(target) as fd:
            self.assertEqual(fd.read(), "new")

        # Linking over an existing file
        linked = os.path.join(self.dirname, "linked.txt")
        with open(linked, "w") as fd:
            fd.write("old")
        transferFile(ResourcePath(source), ResourcePath(linked), "link", clobber=True)
        with open(linked) as fd:
            self.assertEqual(fd.read(), "new")

    def testWriteObject(self):
        """Test writeObject: clobber, and no partial files on failure"""
        target = ResourcePath(os.path.join(self.dirname, "sub", "spectrum.fits"))
        self.assertTrue(writeObject(DummySpectrum(1), target, clobber=False))
        with self.assertLogs("pfs.drp.stella.export", level="WARNING"):
            self.assertFalse(writeObject(DummySpectrum(2), target, clobber=False))
        with open(target.ospath) as fd:
            self.assertEqual(fd.read(), "1\n")
        self.assertTrue(writeObject(DummySpectrum(3), target, clobber=True))
        with open(target.ospath) as fd:
            self.assertEqual(fd.read(), "3\n")

        failed = ResourcePath(os.path.join(self.dirname, "sub", "failed.fits"))
        with self.assertRaises(RuntimeError):
            writeObject(FailingWriteable(), failed, clobber=False)
        self.assertEqual(self.listFiles(), ["sub/spectrum.fits"])  # Neither target nor temporary file


class TestMemory(lsst.utils.tests.MemoryTestCase):
    pass


def setup_module(module):
    lsst.utils.tests.init()


if __name__ == "__main__":
    runTests(globals())
