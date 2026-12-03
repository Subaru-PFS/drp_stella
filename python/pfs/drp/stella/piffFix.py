"""Monkey-patch PiffPsf so its images are in the right place at half-integer
positions.

``PiffPsf.computeImage`` draws the image with ``piff.PSF.draw``, which centers
the stamp (for odd dimensions) on pixel ``ceil(x - 0.5)``, i.e., rounding
half-integers down. But ``PiffPsf._doBBox`` sets the bounding box from
``Point2I(position)``, which rounds half-integers up. At an exact half-integer
coordinate, the image is therefore labelled with a bounding box that is offset
by +1 pix from where the PSF was drawn.

Here, we replace ``PiffPsf._doBBox`` with a version that uses the same
rounding as ``piff.PSF.draw``. This can be removed once the problem is fixed
in ``meas_extensions_piff``; ``tests/test_piffFix.py`` will fail when that
happens.
"""

from typing import Optional

import numpy as np
from lsst.geom import Box2I, Point2D, Point2I

__all__ = ("piffBBox",)

try:
    from lsst.meas.extensions.piff.piffPsf import PiffPsf
except ImportError:
    PiffPsf = None


def piffBBox(self, position: Point2D, center: Optional[bool]) -> Box2I:
    """Bounding box for a PiffPsf image, consistent with ``piff.PSF.draw``

    Parameters
    ----------
    position : `lsst.geom.Point2D`
        Position at which the PSF is realized.
    center : `bool` or `None`
        Piff convention for the center: `None` means the PSF is drawn at the
        position; `True` means it is drawn in the center of the image.

    Returns
    -------
    bbox : `lsst.geom.Box2I`
        Bounding box for the image.
    """
    origin = -(self.dimensions // 2)
    if center is None:
        # Same rounding as piff.PSF.draw
        xCenter = int(np.ceil(position.getX() - (0.5 if self.dimensions.getX() % 2 == 1 else 0.0)))
        yCenter = int(np.ceil(position.getY() - (0.5 if self.dimensions.getY() % 2 == 1 else 0.0)))
        origin = Point2I(xCenter, yCenter) + origin
    return Box2I(Point2I(origin), self.dimensions)


if PiffPsf is not None:
    _originalDoBBox = PiffPsf._doBBox
    PiffPsf._doBBox = piffBBox
