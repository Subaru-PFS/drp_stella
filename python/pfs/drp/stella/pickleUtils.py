""" Allow pickling an lsst.afw.image.VisitInfo"""
import copyreg
from lsst.afw.image import VisitInfo
from lsst.afw.coord import Observatory, Weather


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
