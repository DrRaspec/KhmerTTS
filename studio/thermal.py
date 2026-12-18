"""Read the computer's heat level without extra packages, to stop long generations safely."""

import ctypes
import ctypes.util
import sys
from pathlib import Path

LEVELS = ["normal", "warm", "hot", "critical"]
LABELS = {"normal": "Normal", "warm": "Warm", "hot": "Hot", "critical": "Critical"}
# Settings choice -> lowest level that stops generation (None = never stop).
HEAT_LIMITS = {
    "Off": None,
    "Warm · stop early": "warm",
    "Hot · recommended": "hot",
    "Critical only": "critical",
}
DEFAULT_HEAT_LIMIT = "Hot · recommended"
LINUX_LEVELS_C = [(95, "critical"), (85, "hot"), (75, "warm")]


def _mac_level():
    # NSProcessInfo.thermalState: 0 nominal, 1 fair, 2 serious, 3 critical.
    objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
    ctypes.cdll.LoadLibrary(ctypes.util.find_library("Foundation"))
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.sel_registerName.restype = ctypes.c_void_p
    send = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
    send_long = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
    info = send(objc.objc_getClass(b"NSProcessInfo"), objc.sel_registerName(b"processInfo"))
    state = send_long(info, objc.sel_registerName(b"thermalState"))
    return LEVELS[state] if 0 <= state < len(LEVELS) else None


def _linux_level():
    temps = []
    for zone in Path("/sys/class/thermal").glob("thermal_zone*/temp"):
        try:
            temps.append(int(zone.read_text().strip()) / 1000)
        except (OSError, ValueError):
            continue
    if not temps:
        return None
    hottest = max(temps)
    return next((level for limit, level in LINUX_LEVELS_C if hottest >= limit), "normal")


def heat_level():
    """Return normal/warm/hot/critical, or None when this computer cannot report it."""
    try:
        if sys.platform == "darwin":
            return _mac_level()
        if sys.platform.startswith("linux"):
            return _linux_level()
    except (OSError, AttributeError, TypeError):
        return None
    return None


def too_hot(limit_choice, level=None):
    """True when the current level reaches the chosen limit."""
    limit = HEAT_LIMITS.get(limit_choice, HEAT_LIMITS[DEFAULT_HEAT_LIMIT])
    level = heat_level() if level is None else level
    if limit is None or level is None:
        return False
    return LEVELS.index(level) >= LEVELS.index(limit)


def heat_label(level=None):
    level = heat_level() if level is None else level
    return LABELS.get(level, "Not available")
