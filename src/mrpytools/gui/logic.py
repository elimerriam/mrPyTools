"""GUI logic without Qt: what every control shows, and what every control does.

The Qt window (gui/mainwindow.py) is a thin shell around this module:

* :func:`widget_state` computes, from the view, the full state of the left column (values,
  ranges, visibility, enabling) -- the job of MATLAB's mlrGuiSet. The window calls it after any
  change and applies the result with widget signals blocked.
* the ``on_*`` functions are the control callbacks of mrLoadRetGUI.m / GLM_v2Plugin.m ported
  1:1 (view_set calls); they return True when the display must be refreshed.
* :func:`mouse_coords` maps an image pixel to base/scan/magnet coordinates and the overlay
  value (mlrGetMouseCoords + mrInterrogator's status text).

Everything here runs without Qt, so it is unit-tested in tests/test_gui_logic.py.
"""

from __future__ import annotations

import os

import numpy as np

from ..io.matfile import is_empty
from ..core.mlr import mlr
from ..core.paramsinfo import this_num2str
from ..core.ui import report_error
from ..mlab import mround
# MATLAB's num2str (mlab's): the text the edit boxes beside the sliders show by default
# (gui/widgets.py SliderEdit) -- mlrGuiSet writes the scan, slice, cortical depths, rotate and
# tilt with num2str (0.123456 is '0.12346': an edit reads the text back). It writes the overlay
# min / max, baseGamma and alpha with its thisNum2str (mlrGuiSet.m:754-760) -- core/paramsinfo.py
# this_num2str, mrParamsDialog's, the same function: '%.6f' for a value that is no whole number,
# num2str for one, NaN and Inf as MATLAB writes them (re-exported: gui.logic.this_num2str), which
# gui/mainwindow.py gives only the overlay min / max boxes so far. (The window had its own copy,
# num2str6, until 2026-12-16: NaN 'nan', Inf 'inf', 1e16 '10000000000000000' where MATLAB writes
# 'NaN', 'Inf', '1e+16'.)
from ..mlab import num2str  # noqa: F401  (re-exported: gui.logic.num2str)

__all__ = ["DISPLAY_MODES", "widget_state", "this_num2str", "clipping_labels", "mouse_coords",
           "update_gui_state", "interrogator_choices", "interrogate_click", "interrogate_coords", "check_interrogator", "coords_from_base",
           "interrogator_acts", "multi_axis_mode", "multi_mouse_coords", "on_multi_click", "surface_mouse_coords",
           "on_arrow_key", "registry_actions_state", "image_marks", "mouse_moved", "mouse_pressed"]

# GLM_v2 roiDisplayModePopup entries and their showROIs values (GLM_v2Plugin.m:141-161, 408-428)
DISPLAY_MODES = [("Selected ROIs (Voxels)", "selected"), ("Selected ROIs (Perimeter)", "selected perimeter"),
                 ("ROIs group (Voxels)", "group"), ("ROIs group (Perimeter)", "group perimeter"),
                 ("All ROIs (Voxels)", "all"), ("All ROIs (Perimeter)", "all perimeter"), ("Hide", "hide")]


def _vg(v, *a):
    from ..core.view import view_get
    return view_get(v, *a)


def _vs(v, *a):
    from ..core.view import view_set
    return view_set(v, *a)


def _num(x, default=None):
    if is_empty(x):
        return default
    return float(np.ravel(np.asarray(x, dtype=float))[0])


def _ints(x) -> list[int]:
    if is_empty(x):
        return []
    return [int(round(float(t))) for t in np.ravel(np.asarray(x, dtype=float))]


# ----------------------------------------------------------------------------------------------
# state of the left column (mlrGuiSet)
# ----------------------------------------------------------------------------------------------
def clipping_labels(v, overlay_list) -> list[str]:
    """mlrGuiSet 'clippingOverlays': overlay names with '* ' if the clip cuts into the data range
    (or min == max clip), '  ' otherwise."""
    names = list(_vg(v, "overlayNames") or [])
    out = []
    for o in overlay_list:
        clip = np.ravel(np.asarray(_vg(v, "overlayClip", o), dtype=float)) if not is_empty(_vg(v, "overlayClip", o)) else None
        mn = _vg(v, "minOverlaydata", o)
        mx = _vg(v, "maxOverlaydata", o)
        star = False
        if clip is not None:
            star = ((not is_empty(mn) and clip[0] - _num(mn) > 1e-7)
                    or (not is_empty(mx) and _num(mx) - clip[1] > 1e-7)
                    or clip[0] == clip[1])
        out.append(("* " if star else "  ") + (names[o - 1] if 0 < o <= len(names) else "?"))
    return out


def update_gui_state(v, clip_across: bool, clipping_value: int, alpha=None, omin=None, omax=None):
    """Keep the widget values of ``v``'s window (``mlr.ui.view_gui_state(v)``: read by viewGet's
    GUI branches -- clippingOverlayList, curClippingOverlay, alpha, overlayMin/Max) consistent
    with the widgets. Returns them (an empty dict, kept nowhere, for a view without a window
    while windows are open)."""
    gs = mlr.ui.view_gui_state(v, create=True)
    if gs is None:
        gs = {}
    gs["clipAcrossOverlays"] = bool(clip_across)
    lst = _ints(_vg(v, "clippingOverlayList"))
    gs["clippingOverlaysListbox"] = clipping_labels(v, lst) if lst else []
    gs["clippingOverlaysValue"] = max(1, min(int(clipping_value or 1), max(1, len(lst))))
    for k, val in (("alphaSlider", alpha), ("overlayMinSlider", omin), ("overlayMaxSlider", omax)):
        if val is None:
            gs.pop(k, None)
        else:
            gs[k] = val
    return gs


def widget_state(v) -> dict:
    """Everything the left column, title and colorbar need, computed from the view."""
    from ..core.prefs import get_pref
    s = {}
    groups = list(_vg(v, "groupNames") or [])
    s["groups"] = groups
    s["group"] = int(_num(_vg(v, "curGroup"), 1))
    n_scans = int(_vg(v, "nScans") or 0)
    s["nScans"] = n_scans
    s["scan"] = int(_num(_vg(v, "curScan"), 1))
    desc = _vg(v, "description") if n_scans else ""
    s["title"] = f"{_vg(v, 'homeDir')}: {desc or ''}"
    bases = list(_vg(v, "baseNames") or [])
    s["bases"] = bases
    cur_base = _vg(v, "curBase")
    s["base"] = int(_num(cur_base, 0)) if bases else 0
    bt = int(_num(_vg(v, "baseType"), 0)) if bases else 0
    s["baseType"] = bt
    multi = int(_num(_vg(v, "baseMultiAxis"), 0)) if bases else 0
    s["multiAxis"] = multi
    if bases:
        dims = [int(d) for d in np.ravel(_vg(v, "baseDims"))]
        si = _vg(v, "baseSliceIndex")
        s["nSlices"] = dims[int(si) - 1] if bt == 0 and si is not None else 1
        s["slice"] = int(_num(_vg(v, "curSlice"), 1))
        s["sliceOrientation"] = int(_num(_vg(v, "sliceOrientation"), 1))
        s["gamma"] = _num(_vg(v, "baseGamma"), 1.0)
        s["rotate"] = _num(_vg(v, "baseRotate"), 0.0)
        s["tilt"] = _num(_vg(v, "baseTilt"), 0.0)
        cd = _vg(v, "corticalDepth")
        cd = [float(x) for x in np.ravel(cd)] if not is_empty(cd) else [0.5, 0.5]
        s["depth"] = (min(cd), max(cd))
        gsb = _vg(v, "displayGyrusSulcusBoundary")
        s["gyrus"] = bool(_num(gsb, 0))
    else:
        s.update(nSlices=1, slice=1, sliceOrientation=1, gamma=1.0, rotate=0.0, tilt=0.0, depth=(0.5, 0.5), gyrus=False)
    bins = int(get_pref("corticalDepthBins") or 11)
    s["depthBins"] = bins
    # rows that swap with the base type (mlrGuiSet 'baseType')
    s["showSlice"] = bt == 0
    s["showDepth"] = bt >= 1
    s["showTilt"] = bt == 2 or (bt == 0 and multi > 0)
    s["showGyrus"] = bt == 1
    # ROIs
    s["rois"] = list(_vg(v, "roiNames") or [])
    s["curROI"] = _ints(_vg(v, "curROI"))
    s["labelROIs"] = bool(_num(_vg(v, "labelROIs"), 0))
    show = _vg(v, "showROIs") or "all perimeter"
    s["showROIs"] = show
    modes = [m for _, m in DISPLAY_MODES]
    s["displayMode"] = modes.index(show) if show in modes else 5
    # analyses / overlays
    s["analyses"] = list(_vg(v, "analysisNames") or [])
    s["analysis"] = int(_num(_vg(v, "curAnalysis"), 0)) if s["analyses"] else 0
    s["overlays"] = list(_vg(v, "overlayNames") or []) if s["analyses"] else []
    s["curOverlay"] = _ints(_vg(v, "curOverlay")) if s["overlays"] else []
    s["clipAcross"] = bool(_num(_vg(v, "clipAcrossOverlays"), 0)) if s["analyses"] else False
    s["overlayControlsEnabled"] = len(s["curOverlay"]) <= 1
    s["alpha"] = _num(_vg(v, "alpha", s["curOverlay"][0]) if s["curOverlay"] else None, 1.0)
    return s


def overlay_minmax_state(v, clipping_overlay):
    """(range, min value, max value, min text, max text) for the Min/Max controls of the given
    clipping overlay (mlrGuiSet overlayMin/Max/MinRange/MaxRange), or None."""
    if is_empty(clipping_overlay):
        return None
    o = int(_num(clipping_overlay))
    rng = _vg(v, "overlayRange", o)
    clip = _vg(v, "overlayClip", o)
    if is_empty(rng) or is_empty(clip):
        return None
    rng = [float(x) for x in np.ravel(rng)]
    clip = [float(x) for x in np.ravel(clip)]
    lo = clip[0] if clip[0] % 1 == 0 else np.floor(clip[0] * 1e6) / 1e6
    hi = clip[1] if clip[1] % 1 == 0 else np.ceil(clip[1] * 1e6) / 1e6
    lo_s = min(max(lo, rng[0]), rng[1])           # clipToSlider
    hi_s = min(max(hi, rng[0]), rng[1])
    return rng, lo_s, hi_s, this_num2str(lo_s), this_num2str(hi_s)


# ----------------------------------------------------------------------------------------------
# callbacks (mrLoadRetGUI.m / GLM_v2Plugin.m); each returns True if a redraw is needed
# ----------------------------------------------------------------------------------------------
def on_group(v, index1):
    _vs(v, "curGroup", int(index1)); return True


def on_scan(v, value):
    _vs(v, "curScan", int(round(value))); return True


def on_base(v, index1):
    _vs(v, "curBase", int(index1)); return True


def on_slice(v, value):
    _vs(v, "curSlice", int(round(value))); return True


def on_slice_orientation(v, name):
    _vs(v, "sliceOrientation", name); return True


def on_multi_axis(v, k):
    _vs(v, "baseMultiAxis", int(k)); return True


def on_depth(v, which: str, new_value: float, linked: bool, cur_min: float, cur_max: float):
    """corticalDepthSlider/Text (min) and corticalMaxDepthSlider/Text (max) with GLM_v2's Fix
    Depth Range: with the link on, both ends move by the same amount; the move is rejected
    (returns False) if the other end would leave [0, 1]."""
    if linked:
        if which == "min":
            other = cur_max + new_value - cur_min
            if not (0 <= other <= 1):
                return False
            _vs(v, "corticalMinDepth", new_value)
            _vs(v, "corticalMaxDepth", other)
        else:
            other = cur_min + new_value - cur_max
            if not (0 <= other <= 1):
                return False
            _vs(v, "corticalMinDepth", other)
            _vs(v, "corticalMaxDepth", new_value)
        return True
    _vs(v, "corticalMinDepth" if which == "min" else "corticalMaxDepth", new_value)
    return True


def on_gamma(v, value):
    _vs(v, "baseGamma", float(value)); return True


def on_rotate(v, value):
    _vs(v, "rotate", float(value)); return True


def on_tilt(v, value):
    _vs(v, "tilt", float(value)); return True


def on_gyrus(v, on):
    _vs(v, "displayGyrusSulcusBoundary", 1 if on else 0); return True


def on_label_rois(v, on):
    _vs(v, "labelROIs", 1 if on else 0); return True


def on_display_mode(v, index0):
    _vs(v, "showROIs", DISPLAY_MODES[int(index0)][1]); return True


def on_roi_selection(v, rois1):
    if rois1:
        _vs(v, "curROI", np.array([rois1], dtype=float) if len(rois1) > 1 else float(rois1[0]))
    return True


def on_analysis(v, index1):
    _vs(v, "curAnalysis", int(index1)); return True


def on_clip_across(v, on):
    _vs(v, "clipAcrossOverlays", 1 if on else 0); return True


def on_overlay_selection(v, overlays1):
    if overlays1:
        _vs(v, "curOverlay", np.array([overlays1], dtype=float) if len(overlays1) > 1 else float(overlays1[0]))
    return True


def on_overlay_min(v, value, slider_range, from_text: bool):
    """overlayMinSlider/Text: a typed value below the slider minimum widens overlay.range; above
    the slider maximum it is clipped."""
    lo, hi = slider_range
    if from_text:
        if value > hi:
            value = hi
        elif value < lo:
            _vs(v, "overlayRange", np.array([[value, hi]]))
    _vs(v, "overlayMin", float(value), _vg(v, "curClippingOverlay"))
    return True


def on_overlay_max(v, value, slider_range, from_text: bool):
    """overlayMaxSlider/Text: a typed value above the slider maximum widens overlay.range; below
    the slider minimum it is clipped."""
    lo, hi = slider_range
    if from_text:
        if value > hi:
            _vs(v, "overlayRange", np.array([[lo, value]]))
        elif value < lo:
            value = lo
    _vs(v, "overlayMax", float(value), _vg(v, "curClippingOverlay"))
    return True


def on_alpha(v, value):
    _vs(v, "alpha", float(value)); return True


# ----------------------------------------------------------------------------------------------
# mouse -> coordinates (mlrGetMouseCoords, mrInterrogator status text)
# ----------------------------------------------------------------------------------------------
def mouse_coords(v, row: int, col: int):
    """For 1-based image pixel (row, col) of the displayed 2-D slice: dict with 'base' (not
    rounded), 'scan' (rounded, None outside the scan), 'tal' or 'magnet', 'overlayName',
    'overlayValue' (raw scan voxel value, as viewGet overlayDataVal); None outside the image."""
    csb = _vg(v, "cursliceBaseCoords")
    if is_empty(csb):
        return None
    csb = np.asarray(csb, dtype=float)
    if csb.ndim == 4:
        csb = csb[:, :, :, 0]
    if not (1 <= row <= csb.shape[0] and 1 <= col <= csb.shape[1]):
        return None
    return coords_from_base(v, csb[row - 1, col - 1, :3])


def coords_from_base(v, base):
    """The rest of mlrGetMouseCoords for a base-voxel position: scan (rounded; None outside the
    scan), Talairach or magnet coordinates and the current overlay's raw value."""
    from ..core.xforms import shift_origin_xform
    base = np.asarray(base, dtype=float)
    out = {"base": base, "scan": None, "tal": None, "magnet": None, "overlayName": None, "overlayValue": None}
    if np.all(base == 0) or np.any(np.isnan(base)):
        return out
    hb = np.r_[base, 1.0]
    b2s = _vg(v, "base2scan")
    if not is_empty(b2s):
        sc = mround(np.asarray(b2s) @ hb)
        dims = np.ravel(_vg(v, "scanDims")) if not is_empty(_vg(v, "scanDims")) else None
        if dims is not None and np.all(sc[:3] >= 1) and np.all(sc[:3] <= dims[:3]):
            out["scan"] = sc[:3].astype(int)
    b2t = _vg(v, "base2tal")
    if not is_empty(b2t):
        t = np.asarray(b2t) @ hb
        out["tal"] = mround(t[:3])
    else:
        q = _vg(v, "baseQform")
        if not is_empty(q):
            out["magnet"] = (np.asarray(q) @ shift_origin_xform() @ hb)[:3]
    co = _vg(v, "curOverlay")
    if out["scan"] is not None and not is_empty(co):
        names = _vg(v, "overlayNames") or []
        o = _ints(co)[0]
        out["overlayName"] = names[o - 1] if 0 < o <= len(names) else None
        try:
            val = _vg(v, "overlayDataVal", *[float(x) for x in out["scan"]])
            out["overlayValue"] = None if is_empty(val) else float(np.ravel(val)[0])
        except Exception as e:  # noqa: BLE001   (every mouse move: logged once, no dialog)
            report_error(e, "(overlay value under the mouse)", quiet=True)
            out["overlayValue"] = None
    return out


def format_coords(c) -> dict:
    """Status-line strings (mrInterrogator: 'Scan [%i %i %i]', 'Base [%0.4g ...]',
    'Talairach [%0.4g ...]' / 'Magnet [%0.1f ...]', 'Overlay [%f]')."""
    if c is None:
        return {"scan": "", "base": "", "third": "", "thirdLabel": "Magnet", "overlay": "", "overlayLabel": ""}
    def g4(x):
        return f"{x:.4g}"
    out = {"scan": "" if c["scan"] is None else "[" + " ".join(str(int(x)) for x in c["scan"]) + "]",
           "base": "[" + " ".join(g4(x) for x in c["base"]) + "]"}
    if c["tal"] is not None:
        out["thirdLabel"] = "Talairach"
        out["third"] = "[" + " ".join(g4(x) for x in c["tal"]) + "]"
    elif c["magnet"] is not None:
        out["thirdLabel"] = "Magnet"
        out["third"] = "[" + " ".join(f"{x:.1f}" for x in c["magnet"]) + "]"
    else:
        out["thirdLabel"], out["third"] = "Magnet", ""
    out["overlayLabel"] = c["overlayName"] or ""
    out["overlay"] = "" if c["overlayValue"] is None else f"[{c['overlayValue']:f}]"
    return out


# ----------------------------------------------------------------------------------------------
# interrogator (mrInterrogator.m: mouseDownHandler, interrogatorHandler, defaultInterrogatorsHandler)
# ----------------------------------------------------------------------------------------------
def interrogator_choices() -> list:
    """Entries of the interrogator popup after its title ("Interrogator"): the interrogators this
    program can run."""
    from ..plot.interrogators import INTERROGATORS
    return list(INTERROGATORS)


def interrogate_click(v, row: int, col: int, name: str, shift: bool = False):
    """Mouse click on image pixel (row, col) with the interrogator ``name``: returns the
    interrogator's FigureSpec, or None (click outside the scan, unknown interrogator, or the
    interrogator declined). Errors raised by the interrogator propagate (mrErrorDlg)."""
    return interrogate_coords(v, mouse_coords(v, row, col), name, shift)


def interrogate_coords(v, c, name: str, shift: bool = False, runner=None):
    """mrInterrogator mouseDownHandler for mouse coordinates ``c`` (as ``mouse_coords``). Returns
    the interrogator's FigureSpec, or what an interrogator that acts returns (makeFlat: None, its
    BackgroundJob when ``runner`` -- the window's job runner -- took the work, or the new base);
    None for a click outside the scan, which MATLAB also does not pass on."""
    from ..plot.interrogators import run_interrogator, set_mouse_down_coords
    if c is None or c["scan"] is None:
        if c is not None:
            set_mouse_down_coords(v, None, c["base"])
        return None
    return run_interrogator(v, name, c["scan"], c["base"], shift_down=shift, runner=runner)


def interrogator_acts(name: str) -> bool:
    """True when the interrogator ``name`` acts rather than plots (makeFlat): the window gives it
    its job runner and opens no graph window for it."""
    from ..plot.interrogators import acts_in_background
    return acts_in_background(name)


def check_interrogator(name: str, previous: str) -> str:
    """interrogatorHandler: a name that is not a known function goes back to the old one."""
    from ..plot.interrogators import find_interrogator
    return name.strip() if find_interrogator(name) is not None else previous


# ----------------------------------------------------------------------------------------------
# what interrogators do to the main image (plot/mainimage.py): marks until the next redraw, and
# mouse functions (searchForVoxel's continuous mode) -- MATLAB's plot on the main axes after
# refreshMLRDisplay, and set(fig,'WindowButtonMotionFcn'/'WindowButtonDownFcn',...)
# ----------------------------------------------------------------------------------------------
def image_marks(v):
    """The marks the window draws over the main image with this redraw (call once per redraw):
    an :class:`~mrpytools.plot.mainimage.ImageMarks` left since the last redraw, or None --
    marks that an earlier redraw showed are dropped now, as MATLAB's last until the next
    refreshMLRDisplay."""
    from ..plot.mainimage import marks_to_draw
    return None if v is None else marks_to_draw(v)


def mouse_moved(v, coords) -> bool:
    """The mouse moved over the main image (``coords`` as mouse_coords / surface_mouse_coords /
    multi_mouse_coords give them, None off the image): call the view's mouse-move function if an
    interrogator installed one (searchForVoxel's continuous mode). Its errors are logged once per
    code location, without a dialog (it runs on every move). Returns True if there was one."""
    from ..plot.mainimage import mouse_functions
    move = None if v is None else mouse_functions(v)[0]
    if move is None:
        return False
    try:
        move(coords)
    except Exception as e:  # noqa: BLE001   (every mouse move: logged once, no dialog)
        report_error(e, "(mouse move function)", quiet=True)
    return True


def mouse_pressed(v, coords) -> bool:
    """A click on the main image: if an interrogator installed a mouse-down function on the view
    (searchForVoxel's continuous mode: a click ends it), it takes the click -- True: the window
    does nothing else with it (no interrogator, no multi-axis cursor move), as MATLAB's replaced
    WindowButtonDownFcn. Its errors are reported. False: no such function."""
    from ..plot.mainimage import mouse_functions
    down = None if v is None else mouse_functions(v)[1]
    if down is None:
        return False
    try:
        down(coords)
    except Exception as e:  # noqa: BLE001   (mrErrorDlg)
        report_error(e, "(mouse down function)")
    return True


# ----------------------------------------------------------------------------------------------
# multi-axis display (baseMultiAxis 1 / 2): mrLoadRetGUI WindowButtonDown / MotionFcn
# ----------------------------------------------------------------------------------------------
def multi_axis_mode(v) -> int:
    """0 single, 1 three slices + 3-D, 2 3-D only; only volumes (baseType 0) can be multi-axis."""
    bn = _vg(v, "currentBase")
    if is_empty(bn) or int(_vg(v, "baseType")) != 0:
        return 0
    m = _vg(v, "baseMultiAxis")
    return 0 if is_empty(m) else int(m)


def multi_mouse_coords(v, slice_index: int, shape, row: int, col: int):
    """mlrGetMouseCoords in multi-axis mode: ``shape`` = (rows, cols) of the unrotated image of
    slice orientation ``slice_index``; (row, col) = displayed (rotated) pixel, 1-based."""
    from .multiaxis import mouse_base_coords
    base = mouse_base_coords(slice_index, shape, row, col, _vg(v, "curCoords"))
    if base is None:
        return None
    c = coords_from_base(v, base)
    c["inAxis"] = slice_index
    return c


def on_multi_click(v, slice_index: int, shape, row: int, col: int):
    """Click in a slice axis: curCoords = the clicked base voxel, curSlice follows
    (mrLoadRetGUI figure_WindowButtonDownFcn). Returns True when the display must be refreshed."""
    from ..core.view import view_set
    c = multi_mouse_coords(v, slice_index, shape, row, col)
    if c is None:
        return False
    cur = [float(x) for x in c["base"]]
    view_set(v, "curCoords", cur)
    view_set(v, "curSlice", cur[int(_vg(v, "baseSliceIndex")) - 1])
    return True


# ----------------------------------------------------------------------------------------------
# surfaces (mlrGetMouseCoords, baseType 2)
# ----------------------------------------------------------------------------------------------
def surface_mouse_coords(v, vertex: int):
    """mlrGetMouseCoords for a picked surface vertex (0-based): its base coordinates are the coordMap
    coordinates at the middle of the selected cortical depth range (rounded)."""
    cm = _vg(v, "baseCoordMap")
    if is_empty(cm):
        return None
    coords = np.asarray(cm.coords, dtype=float)
    coords = coords.reshape(coords.shape + (1,) * (5 - coords.ndim), order="F")     # (1, V, 1, 3, nDepths)
    if not (0 <= vertex < coords.shape[1]):
        return None
    cd = np.ravel(np.asarray(_vg(v, "corticalDepth"), dtype=float))
    k = max(1, int(np.ceil(np.mean(cd) * coords.shape[4])))
    c = coords_from_base(v, mround(coords[0, vertex, 0, :, k - 1]))
    c["vertex"] = int(vertex)
    return c


# ----------------------------------------------------------------------------------------------
# arrow keys (mrAcceleratorKeys, inactive in MATLAB; an opt-in View option here)
# ----------------------------------------------------------------------------------------------
def on_arrow_key(v, key: str) -> bool:
    """Left/Right: previous/next slice; Up/Down: previous/next scan (clipped to the available range).
    Returns True when the display must be refreshed."""
    s = widget_state(v)
    if key in ("left", "right"):
        n = int(s.get("nSlices") or 1)
        cur = int(s.get("slice") or 1)
        new = min(max(cur + (1 if key == "right" else -1), 1), n)
        return new != cur and on_slice(v, new)
    if key in ("up", "down"):
        n = int(s.get("nScans") or 1)
        cur = int(_vg(v, "curScan") or 1)
        new = min(max(cur + (1 if key == "down" else -1), 1), n)
        return new != cur and on_scan(v, new)
    return False


# ----------------------------------------------------------------------------------------------
# the registry's menu items (plugins/registry.py): what the window shows when a menu opens
# ----------------------------------------------------------------------------------------------
def registry_actions_state(v, names, busy: bool = False) -> dict:
    """For the registry menu items ``names``: ``name -> (enabled, text)`` as the window shows
    them when their menu opens -- placeholders disabled; while a background job runs (``busy``)
    only the ``concurrent`` items enabled (one analysis at a time); otherwise the ``enable_if``
    rule (mlrGuiSet's enabling: Calculate Distance only on a flat base); the text from the
    ``label_for`` rule (the Flat Viewer item reads 'Surface Viewer' for a surface). Unknown names
    are left out."""
    from ..plugins.registry import entry_enabled, entry_label, menu_entry
    out = {}
    for name in names:
        entry = menu_entry(name)
        if entry is None:
            continue
        enabled = entry.run is not None and (entry.concurrent or not busy) \
            and entry_enabled(entry, v)
        out[name] = (bool(enabled), entry_label(entry, v))
    return out
