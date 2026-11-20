"""mrGetPref / mrSetPref equivalents.

Preferences are read from MATLAB's own file (``~/.mrDefaults.mat``, variable ``prefs``) when it
exists, so the Python version uses the same interpolation method, colour blending, cortical
depth bins, ROI colours, ... as your MATLAB mrTools. Missing preferences fall back to the
defaults in ``mrGetPref.m`` (the first entry of each list of choices).

``set_pref`` changes the value for this Python session only, unless ``save=True``; saving
writes the MATLAB file back (keeping every other variable/field in it).
"""

from __future__ import annotations

import os

import numpy as np

from ..io import matfile
from ..io.matfile import MatStruct

__all__ = ["get_pref", "set_pref", "pref_names", "pref_choices", "defaults_filename", "reload_prefs"]

_COLOR_CHOICES = ["yellow", "magenta", "cyan", "red", "green", "blue", "orange", "purple",
                  "white", "black", "none"]

# name -> default (list = choices; first is the default), exactly as mrGetPref.m
_PREF_DEFAULTS = {
    "overwritePolicy": ["Ask", "Merge", "Rename", "Overwrite"],
    "verbose": ["No", "Yes"],
    "graphWindow": ["Replace", "Make new"],
    "checkParamsConsistency": ["Yes", "No"],
    "maxBlocksize": 250000000.0,
    "roiCacheSize": 100.0,
    "baseCacheSize": 50.0,
    "overlayCacheSize": 50.0,
    "defaultPrecision": "double",
    "defaultInterrogators": None,
    "systemInterrogators": None,
    "interrogatorPaths": "",
    "importROIPath": None,
    "volumeDirectory": "",
    "niftiFileExtension": [".img", ".nii"],
    "fslPath": "FSL not installed",
    "selectedROIColor": _COLOR_CHOICES,
    "roiContourWidth": 1.0,
    "roiPolygonMethod": ["getpts", "roipoly", "getptsNoDoubleClick"],
    "interpMethod": ["nearest", "linear", "spline", "cubic"],
    "corticalDepthBins": 11.0,
    "roiCorticalDepthDisplayRatio": 0.5,
    "multiSliceProjectionMethod": ["Average", "Maximum Intensity Projection"],
    "colorBlending": ["Additive", "Alpha blend", "Contours"],
    "overlayRangeBehaviour": ["Classic", "New"],
    "baseNaNsColor": ["Black", "White", "Transparent"],
    "pluginPaths": "",
    "selectedPlugins": "",
    "statisticalTestOutput": ["P value", "Z value", "-log10(P) value"],
    "site": "NYU",
    "magnet": [["Allegra 3T", "other"]],
    "coil": [["LifeService", "Siemens birdcage", "Nova birdcage", "Nova surface",
              "Nova quadrapus", "Nova visual array", "other"]],
    "pulseSequence": [["cbi_ep2d_bold", "other"]],
    "maxArrayWidthForParamsDialog": 25.0,
    "maxArrayHeightForParamsDialog": 50.0,
    "mlrVolDisplayControls": False,
    "mlrVolOverlayAlpha": 0.8,
    "motionCompDefaultParams": None,
    "colorNames": [],
    "mlrPath": "",
    "vistaPath": "",
    "lastPath": "",
    "overlayCombineTransformPaths": "",
    "roiTransformPaths": "",
}

_state = {"loaded": False, "prefs": {}, "file": None, "raw": None}


def defaults_filename() -> str:
    """mrDefaultsFilename: ``$MRPY_MRDEFAULTS`` if set, else ``~/.mrDefaults.mat``."""
    env = os.environ.get("MRPY_MRDEFAULTS")
    if env:
        return env if env.endswith(".mat") else env + ".mat"
    return os.path.join(os.path.expanduser("~"), ".mrDefaults.mat")


def _is_empty(v):
    return matfile.is_empty(v)


def reload_prefs():
    """(Re)load the MATLAB preferences file (loadMrDefaults)."""
    fn = defaults_filename()
    prefs = {}
    raw = None
    if os.path.isfile(fn):
        try:
            raw = matfile.loadmat(fn)
            p = raw.get("prefs")
            if isinstance(p, MatStruct):
                prefs = dict(p.items())
        except Exception as e:  # pragma: no cover - corrupt prefs file
            import warnings
            warnings.warn(f"could not read {fn}: {e}")
    _state.update(loaded=True, prefs=prefs, file=fn, raw=raw)


def pref_names() -> list[str]:
    return list(_PREF_DEFAULTS)


def pref_choices(name: str):
    d = _PREF_DEFAULTS.get(_canonical(name))
    return d if isinstance(d, list) else None


def _canonical(name: str) -> str:
    low = name.lower()
    for k in _PREF_DEFAULTS:
        if k.lower() == low:
            return k
    return name


def _default(name: str):
    d = _PREF_DEFAULTS.get(name)
    if isinstance(d, list):
        return d[0] if d else None
    return d


def get_pref(name: str):
    """mrGetPref(name)."""
    if not _state["loaded"]:
        reload_prefs()
    name = _canonical(name)
    prefs = _state["prefs"]
    if name in prefs and not _is_empty(prefs[name]):
        value = prefs[name]
    else:
        value = _default(name)
    if name == "selectedROIColor" and _is_empty(value):
        value = "white"
    if name == "systemInterrogators" and _is_empty(value):
        value = ["timecoursePlot", "makeFlat", "searchForVoxel"]
    if name == "defaultInterrogators":
        sysi = get_pref("systemInterrogators")
        if _is_empty(value):
            value = list(sysi)
        else:
            vals = [value] if isinstance(value, str) else [str(x) for x in matfile.as_list(value)]
            value = sorted(set(vals) | set(sysi))  # MATLAB union -> sorted unique
    return value


def set_pref(name: str, value, save: bool = False):
    """mrSetPref(name, value). With ``save=True`` writes ``~/.mrDefaults.mat``."""
    if not _state["loaded"]:
        reload_prefs()
    name = _canonical(name)
    _state["prefs"][name] = value
    if save:
        raw = dict(_state["raw"] or {})
        prefs = raw.get("prefs") if isinstance(raw.get("prefs"), MatStruct) else MatStruct()
        prefs[name] = value
        raw["prefs"] = prefs
        raw.setdefault("figloc", None)
        matfile.savemat(_state["file"] or defaults_filename(), raw)
        _state["raw"] = raw
