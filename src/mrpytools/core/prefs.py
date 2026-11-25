"""mrGetPref / mrSetPref equivalents.

Preferences are read from MATLAB's own file (``~/.mrDefaults.mat``, variable ``prefs``) when it
exists, so the Python version uses the same interpolation method, colour blending, cortical
depth bins, ROI colours, ... as your MATLAB mrTools. Missing preferences fall back to the
defaults in ``mrGetPref.m`` (the first entry of each list of choices).

``set_pref`` changes the value for this Python session only, unless ``save=True``; saving
writes the MATLAB file back (:func:`save_prefs`). The file is shared with MATLAB, which may be
running and saving it too, so a save changes nothing but the preferences it names: the file is
read again just before writing, every other variable and field is written back as read, a read
that finds no complete ``prefs`` struct (MATLAB may be rewriting the file) is tried once more
and then refused, and a file holding something this program cannot write back (a function
handle, an object) is not written at all. :func:`reread_pref` reads one preference from the
file again (Select Plugins, before it changes the selection MATLAB shares).
"""

from __future__ import annotations

import os

import numpy as np

from ..io import matfile
from ..io.matfile import MatOpaque, MatStruct, MatStructArray

__all__ = ["get_pref", "set_pref", "save_prefs", "cellstr", "PrefsFileError", "pref_names",
           "pref_choices", "defaults_filename", "reload_prefs", "reread_pref"]


class PrefsFileError(RuntimeError):
    """The MATLAB preferences file cannot be written without losing something in it, or cannot
    be read completely: :func:`save_prefs` wrote nothing (:func:`reread_pref` read nothing)."""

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
    """mrSetPref(name, value). With ``save=True`` also writes it into ``~/.mrDefaults.mat``
    (:func:`save_prefs`: only this preference changes in the file)."""
    if not _state["loaded"]:
        reload_prefs()
    name = _canonical(name)
    if save:
        save_prefs({name: value})          # (raises before anything changes if it cannot write)
    _state["prefs"][name] = value


def cellstr(names) -> np.ndarray:
    """A MATLAB cellstr for a list of strings, as MATLAB code builds one: a 1 x n cell, or the
    0 x 0 cell ``{}`` when there are none. (A preference that MATLAB indexes with ``{i}`` --
    selectedPlugins -- must be a cell even with a single name: a char array would make
    mlrPlugin fail at every start of mrLoadRet.)"""
    names = [str(n) for n in names]
    out = np.empty((1, len(names)) if names else (0, 0), dtype=object)
    for i, n in enumerate(names):
        out[0, i] = n
    return out


def _has_opaque(v) -> bool:
    """True when ``v`` holds a value matfile reads as a placeholder (function handles, objects,
    sparse matrices: MatOpaque), which would be written back as [] -- lost."""
    if isinstance(v, MatOpaque):
        return True
    if isinstance(v, MatStruct):
        return any(_has_opaque(x) for x in v.values())
    if isinstance(v, MatStructArray):
        return any(_has_opaque(e) for e in v)
    if isinstance(v, np.ndarray) and v.dtype == object:
        return any(_has_opaque(x) for x in v.ravel())
    if isinstance(v, (list, tuple)):
        return any(_has_opaque(x) for x in v)
    if isinstance(v, dict):
        return any(_has_opaque(x) for x in v.values())
    return False


def save_prefs(changes: dict) -> str:
    """mrSetPref's saveMrDefaults for the preferences ``changes`` ({name: value}), written into
    the MATLAB preferences file (:func:`defaults_filename`) so that nothing else in it changes.

    The file is shared with MATLAB, which saves its own copy of all preferences (and figloc,
    its figure positions) whenever it sets one. So the file is read again right before writing
    -- what MATLAB saved since this program loaded it stays --, only the named fields of its
    ``prefs`` struct are replaced, and every other variable and field is written back as read
    (no file yet: ``figloc`` = [] and ``prefs`` with these fields). A file whose read does not
    give a complete ``prefs`` struct -- MATLAB may be rewriting it -- is read again after a
    pause and refused if it still does not (:func:`_read_prefs_file`). Written uncompressed, as
    MATLAB's ``save ... -V6``, through a temporary file renamed into place. Raises
    :class:`PrefsFileError`, writing nothing, when the file cannot be read completely or holds a
    value this program cannot write back (a function handle or an object, which would become
    []). Names are canonicalised as mrSetPref does. Returns the path written."""
    fn = _state["file"] or defaults_filename()
    raw = {}
    if os.path.isfile(fn):
        raw = _read_prefs_file(fn, "the preference was not saved, so as not to lose the "
                                   "preferences in the file")
        if _has_opaque(raw):
            raise PrefsFileError(
                f"{fn} holds values mrPyTools cannot write back (function handles or objects "
                "saved by MATLAB); the preference was not saved, so as not to lose them. Set it "
                f"in MATLAB: mrSetPref({', '.join(repr(_canonical(k)) for k in changes)}, ...)")
    raw = dict(raw)
    old = raw.get("prefs")
    prefs = old.copy(deep=False) if isinstance(old, MatStruct) else MatStruct()
    for name, value in changes.items():
        prefs[_canonical(name)] = value
    raw["prefs"] = prefs
    if "figloc" not in raw:
        raw = {"figloc": None, **raw}
    matfile.savemat(fn, raw, compress=False)
    _state["raw"] = raw
    _state["file"] = fn
    return fn


#: saveMrDefaults.m refuses to save a prefs struct with this many fields or fewer, so a file
#: MATLAB wrote always has more.
MATLAB_MIN_PREFS = 5
#: The pause before a preferences file that did not read completely is read again (seconds).
REREAD_PAUSE = 0.25


def _complete(raw) -> bool:
    """A read of the preferences file that MATLAB could have written: a ``prefs`` struct with
    more fields than saveMrDefaults' minimum."""
    p = raw.get("prefs") if isinstance(raw, dict) else None
    return isinstance(p, MatStruct) and len(p.keys()) > MATLAB_MIN_PREFS


def _read_prefs_file(fn, consequence) -> dict:
    """Read the preferences file ``fn`` for an update, guarding against reading it while MATLAB
    rewrites it (its ``save`` writes the file in place: a read may find only the header, or
    figloc without prefs, and still parse). A read is accepted when it gives a ``prefs`` struct
    with more than 5 fields -- MATLAB never writes fewer (saveMrDefaults.m:36-39). Otherwise
    (or when the read fails) the file is read again after :data:`REREAD_PAUSE`; that read is
    accepted if it is complete, or if the file did not change between the two reads and holds
    a ``prefs`` struct (a stable file with few preferences is not MATLAB's: mrPyTools writes
    one when there was no file). Otherwise :class:`PrefsFileError` (``consequence`` says what
    did not happen). Returns ``{name: value}``."""
    import time
    first = None
    for attempt in (1, 2):
        if attempt == 2:
            time.sleep(REREAD_PAUSE)
        try:
            with open(fn, "rb") as fh:
                data = fh.read()
            raw = matfile.loadmat(data)
        except Exception as e:  # noqa: BLE001
            if attempt == 2:
                raise PrefsFileError(f"Could not read {fn} ({type(e).__name__}: {e}); "
                                     f"{consequence}") from e
            first = None
            continue
        if _complete(raw):
            return raw
        if attempt == 2 and first is not None and data == first \
                and isinstance(raw.get("prefs"), MatStruct):
            return raw
        first = data
    p = raw.get("prefs")
    held = (f"a prefs struct with only {len(p.keys())} field(s)" if isinstance(p, MatStruct)
            else "no prefs struct")
    raise PrefsFileError(f"{fn} holds {held} (MATLAB may be writing it, or it is damaged): "
                         f"{consequence}. Try again; if this persists, check the file in MATLAB "
                         "(mrEditPrefs)")


def reread_pref(name: str):
    """mrGetPref(``name``) as the preferences file holds it now: the file is read again (MATLAB
    may have saved it since this program loaded it) and the session's value of ``name`` replaced
    by the file's -- or forgotten when the file has none, so that the default applies; every
    other preference keeps its session value. No file: the session's value. The read is guarded
    as :func:`save_prefs`'s (:class:`PrefsFileError` when the file cannot be read completely),
    since a value read from a half-written file would then be written back."""
    if not _state["loaded"]:
        reload_prefs()
    name = _canonical(name)
    fn = _state["file"] or defaults_filename()
    if os.path.isfile(fn):
        p = _read_prefs_file(fn, f"{name} was not read from it (a value read from a "
                                 "half-written file could be written back)").get("prefs")
        if isinstance(p, MatStruct) and name in p:
            _state["prefs"][name] = p[name]
        else:
            _state["prefs"].pop(name, None)
    return get_pref(name)
