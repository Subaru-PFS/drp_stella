""" Allow pickling LSST objects that don't natively support it

This covers `lsst.afw.image.VisitInfo` (and its components), and persistable
`lsst.afw.math` kernels and functions.
"""
import copyreg
from lsst.afw.image import VisitInfo
from lsst.afw.coord import Observatory, Weather
from lsst.afw.fits import MemFileManager
import lsst.afw.math as afwMath


VISIT_INFO_ARGS = (
    "exposureTime",
    "darkTime",
    "date",
    "ut1",
    "era",
    "boresightRaDec",
    "boresightAzAlt",
    "boresightAirmass",
    "boresightRotAngle",
    "rotType",
    "observatory",
    "weather",
    "instrumentLabel",
    "id",
    "focusZ",
    "observationType",
    "scienceProgram",
    "observationReason",
    "object",
    "hasSimulatedContent",
)
"""Names of the VisitInfo constructor arguments

Each has a corresponding getter (e.g., ``getExposureTime``).
"""


def unpickleVisitInfo(kwargs):
    """Construct a VisitInfo from keyword arguments

    The `VisitInfo` constructor has many arguments, and their order has
    changed in the past, so we use keyword arguments.

    Parameters
    ----------
    kwargs : `dict`
        Keyword arguments for the `VisitInfo` constructor.

    Returns
    -------
    visitInfo : `lsst.afw.image.VisitInfo`
        Constructed `VisitInfo`.
    """
    return VisitInfo(**kwargs)


def pickleVisitInfo(info):
    kwargs = {name: getattr(info, "get" + name[0].upper() + name[1:])() for name in VISIT_INFO_ARGS}
    return (unpickleVisitInfo, (kwargs,))


def pickleObservatory(obs):
    return (Observatory, (obs.getLongitude(), obs.getLatitude(), obs.getElevation()))


def pickleWeather(weather):
    return (Weather, (weather.getAirTemperature(), weather.getAirPressure(), weather.getHumidity()))


copyreg.pickle(VisitInfo, pickleVisitInfo)
copyreg.pickle(Observatory, pickleObservatory)
copyreg.pickle(Weather, pickleWeather)


def unpicklePersistable(cls, data, size):
    """Unpickle a persistable object from its in-memory FITS representation

    Parameters
    ----------
    cls : `type`
        Class of the object; must have a ``readFits`` class method accepting
        a `lsst.afw.fits.MemFileManager`.
    data : `bytes`
        In-memory FITS representation of the object.
    size : `int`
        Length of ``data``.

    Returns
    -------
    obj : ``cls``
        Unpickled object.
    """
    manager = MemFileManager(size)
    manager.setData(data, size)
    return cls.readFits(manager)


def picklePersistable(obj):
    """Pickle a persistable object via its in-memory FITS representation

    This differs from `lsst.afw.fits.reduceToFits` in that it doesn't
    attempt to provide compression options to ``writeFits``, which
    `lsst.afw.table.io.Persistable` doesn't accept.

    Parameters
    ----------
    obj : `lsst.afw.table.io.Persistable`
        Object to pickle.

    Returns
    -------
    reduced : `tuple` [callable, `tuple`]
        Tuple in the format returned by ``__reduce__``.
    """
    if not obj.isPersistable():
        raise TypeError(f"Cannot pickle non-persistable {type(obj).__name__}")
    manager = MemFileManager()
    obj.writeFits(manager)
    return (unpicklePersistable, (type(obj), manager.getData(), manager.getLength()))


for cls in (
    afwMath.AnalyticKernel,
    afwMath.DeltaFunctionKernel,
    afwMath.FixedKernel,
    afwMath.LinearCombinationKernel,
    afwMath.SeparableKernel,
    afwMath.Chebyshev1Function2D,
    afwMath.GaussianFunction2D,
    afwMath.DoubleGaussianFunction2D,
    afwMath.PolynomialFunction2D,
):
    copyreg.pickle(cls, picklePersistable)
