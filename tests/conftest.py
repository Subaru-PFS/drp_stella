import lsst.utils.tests
import pytest


@pytest.fixture(scope="module", autouse=True)
def initLeakCheck():
    """Record the files open before each test module runs

    `lsst.utils.tests.MemoryTestCase` flags any file open that wasn't open
    when `lsst.utils.tests.init` was last called. Without this, a module that
    doesn't call it in ``setup_module`` compares against an empty set, and
    so flags files open since the process started (e.g., the eups
    ``build.log`` to which stderr is redirected during installation).
    """
    lsst.utils.tests.init()
