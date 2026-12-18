import logging
from typing import Iterable, List

__all__ = ("getLogger", "formatFiberIds")


class _ConsoleHandler(logging.StreamHandler):
    """Console handler added by `getLogger`

    A distinct class, so we can recognise whether a logger already has one.
    """

    pass


def getLogger(name, level=logging.INFO):
    """Return a logger object

    Configures the logger object so it actually works to log output to the
    console. Calling this multiple times for the same ``name`` does not add
    multiple console handlers (which would duplicate every message), but
    does update the level.

    Parameters
    ----------
    name : str
        Name of the logger.
    level : int
        Level of the logger.

    Returns
    -------
    logger: logging.Logger
        Logger object.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    for handler in logger.handlers:
        if isinstance(handler, _ConsoleHandler):
            handler.setLevel(level)
            return logger
    consoleHandler = _ConsoleHandler()
    consoleHandler.setLevel(level)
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    consoleHandler.setFormatter(formatter)
    logger.addHandler(consoleHandler)
    return logger


def formatFiberIds(fiberIds: Iterable[int]) -> List[int]:
    """Return sorted fiber identifiers as python `int`, for logging

    Fiber identifiers from numpy arrays are numpy integers, which are printed
    as, e.g., ``np.int32(651)`` in a list.
    """
    return sorted(int(ff) for ff in fiberIds)
