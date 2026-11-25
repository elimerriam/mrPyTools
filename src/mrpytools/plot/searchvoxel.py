"""The searchForVoxel interrogator (mrLoadRet/Analysis/searchForVoxel.m).

A click with Plots > Interrogate Overlay on and searchForVoxel as the interrogator opens 'Look
for voxel': a base, a slice orientation, the scan voxel (the clicked one), a colour, a search
radius and continuous mode. On OK the view switches to that base, orientation and the slice
through the voxel, and the matching base voxels are marked on the main image: the pixels of the
displayed slice whose rounded base coordinates are nearest the voxel, if within the radius (a
surface: the vertex nearest it). The marks last until the next redraw, as MATLAB's
``hold on; plot(...)`` on the main axes (plot/mainimage.py).

Continuous mode (on by default when there is a volume base): while the dialog is up, a window
(``mlr.ui.show_figure(name='searchForVoxel')``) shows the chosen base's three orthogonal slices
through the base voxel under the mouse, following it over the main image (a mouse function the
window calls: plot/mainimage.py set_mouse_functions); a click on the main image ends it, as do
OK, Cancel and closing the window. ``dispOverlay`` draws the current overlay on those slices.

MATLAB's dialog is modal but -- uiwait -- leaves the main window usable, which continuous mode
needs. Here the dialog is modeless (``mlr.ui.params_dialog`` with callbacks) and OK/Cancel act
through its callbacks; the interrogator returns at once. Without a GUI the dialog answers with
its defaults, as a modal one does: the search runs on the clicked voxel and
:func:`search_for_voxel` returns its :class:`SearchResult`.

Deviations (docs/differences.md, "searchForVoxel"): the orientations act as named (MATLAB's
'axial' shows the sagittal slice and 'sagittal' the axial one); on a surface the mark is on the
vertex nearest the voxel, within the radius (MATLAB plots at the base coordinates in axes whose
x and y are swapped, beside the voxel); continuous mode draws for every orientation choice
(MATLAB only for 'default'), its checkbox can always be changed, it finds the chosen base again
by name when the bases change (MATLAB keeps its number), and turning Plots > Interrogate Overlay
off or on ends it (MATLAB's stays half alive).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, Optional

import numpy as np

from ..core.mlr import mlr
from ..core.view import view_get, view_set
from ..io.matfile import is_empty
from ..mlab import mround
from . import mainimage
from .figure import FigureSpec, Image, Panel, Trace

__all__ = ["SLICE_ORIENTATIONS", "WINDOW_NAME", "DIALOG_TITLE", "SearchResult",
           "search_for_voxel", "search_params_info", "search_for_voxel_apply", "scan_to_base_voxel",
           "match_distance", "nearest_matches", "nearest_vertex", "color_names",
           "continuous_mode_start", "continuous_mode_end", "continuous_mode_active",
           "update_continuous_mode_params", "continuous_mode"]

#: The dialog's slice orientations ('default' keeps the view's).
SLICE_ORIENTATIONS = ("default", "axial", "coronal", "sagittal")
#: The continuous mode's window.
WINDOW_NAME = "searchForVoxel"
DIALOG_TITLE = "Look for voxel"
#: Marker sizes in screen pixels: MATLAB's '.' markers (drawn at a third of MarkerSize): the
#: default 6 on the image, MarkerSize 30 on a surface.
MARK_SIZE_2D = 6.0
MARK_SIZE_SURFACE = 12.0


class SearchResult(NamedTuple):
    """What the search found: ``base_voxel`` (the scan voxel in the base, rounded, 1-based),
    ``points`` (n x 2 marked pixels, x = column, y = row of the displayed image; None on a
    surface), ``vertex`` (the marked surface vertex, 0-based; None on a 2-D base), ``distance``
    (to the nearest match, in base voxels), ``marked`` (False: none within maxSearchRadius)."""
    base_voxel: tuple
    points: Optional[np.ndarray]
    vertex: Optional[int]
    distance: float
    marked: bool


# ----------------------------------------------------------------------------------------------
# the arithmetic
# ----------------------------------------------------------------------------------------------
def scan_to_base_voxel(v, x, y, s) -> np.ndarray:
    """``round(inv(viewGet(v,'base2scan')) * [x y s 1]')`` (current scan and base), the first
    three, as floats. RuntimeError when the view has no base2scan (MATLAB fails on inv([]))."""
    b2s = view_get(v, "base2scan")
    if is_empty(b2s):
        raise RuntimeError(f"(searchForVoxel) No transform from the scan to base "
                           f"{view_get(v, 'baseName')}: has the base been aligned?")
    scan2base = np.linalg.inv(np.asarray(b2s, dtype=float))
    return np.asarray(mround(scan2base @ np.array([x, y, s, 1.0])), dtype=float)[:3]


def match_distance(base_coords, base_voxel) -> np.ndarray:
    """``sqrt(sum((round(cursliceBaseCoords) - baseVoxel).^2, 3))``: each displayed pixel's
    distance from the voxel (rows x cols; NaN where the pixel has no base coordinates)."""
    c = np.asarray(base_coords, dtype=float)
    if c.ndim == 4:                              # (a stack of depths: MATLAB's (:,:,k) is depth 1)
        c = c[:, :, :, 0]
    c = mround(c[:, :, :3])
    bv = np.asarray(base_voxel, dtype=float).ravel()[:3]
    return np.sqrt(((c - bv) ** 2).sum(axis=2))


def nearest_matches(distance):
    """``(minMatchDistance, points)``: the smallest distance (MATLAB's min ignores NaN; NaN if
    every pixel is NaN) and ``[y x] = find(matchDistance == minMatchDistance)`` as n x 2
    ``(x, y)`` = (column, row), 1-based, in find's column-major order."""
    d = np.asarray(distance, dtype=float)
    finite = ~np.isnan(d)
    if not finite.any():
        return float("nan"), np.zeros((0, 2))
    dmin = float(d[finite].min())
    rows, cols = np.nonzero((d == dmin).T)[::-1]          # column-major order
    return dmin, np.column_stack([cols + 1, rows + 1]).astype(float)


def nearest_vertex(v, base_voxel):
    """``(vertex, distance)``: the surface vertex (0-based) whose rounded base coordinates at the
    displayed cortical depth -- the depth the coordinate readout uses, ``ceil(mean(depth) *
    nDepths)`` (mlrGetMouseCoords) -- are nearest the voxel. (None, nan) without a coordMap."""
    cm = view_get(v, "baseCoordMap")
    if is_empty(cm):
        return None, float("nan")
    coords = np.asarray(cm.coords, dtype=float)
    coords = coords.reshape(coords.shape + (1,) * (5 - coords.ndim), order="F")
    cd = np.ravel(np.asarray(view_get(v, "corticalDepth"), dtype=float))
    k = max(1, int(np.ceil(np.mean(cd) * coords.shape[4])))
    c = mround(coords[0, :, 0, :, k - 1])
    d = np.sqrt(((c - np.asarray(base_voxel, dtype=float).ravel()[:3]) ** 2).sum(axis=1))
    finite = ~np.isnan(d)
    if not finite.any():
        return None, float("nan")
    vertex = int(np.flatnonzero(finite)[np.argmin(d[finite])])
    return vertex, float(d[vertex])


def color_names() -> list:
    """``color2RGB`` with no argument: mrTools' colour names, then the user's (pref colorNames)."""
    from ..core.colormaps import COLOR_NAMES
    from ..core.viewget_base_roi import _pref_color_names
    return list(COLOR_NAMES) + [name for name, _ in _pref_color_names()]


def _color_rgb(name) -> tuple:
    from ..core.colormaps import color2rgb
    from ..core.viewget_base_roi import _pref_color_names
    return tuple(float(c) for c in color2rgb(name, _pref_color_names()))


def _int(x) -> int:
    return int(mround(float(np.ravel(x)[0])))


def _num(x, default=0.0) -> float:
    return default if is_empty(x) else float(np.ravel(x)[0])


# ----------------------------------------------------------------------------------------------
# the dialog
# ----------------------------------------------------------------------------------------------
def _first_volume_base(v):
    """``first(find(baseType==0))``: the first volume base, or None."""
    for b in range(1, int(view_get(v, "numBase") or 0) + 1):
        if _num(view_get(v, "baseType", b), -1) == 0:
            return b
    return None


def search_params_info(v, x, y, s) -> tuple:
    """``(paramsInfo, defaults, startBaseNum)`` of 'Look for voxel' for the scan voxel (x, y, s):
    the base list headed by the first volume base (else the current base), the orientations,
    x/y/s within the scan's dimensions, the colours, maxSearchRadius 5, continuousMode on when
    there is a volume base, and -- with an overlay showing -- dispOverlay and overlayAlpha."""
    from ..core.mrinit import put_on_top_of_list
    from ..core.paramsinfo import defaults_of, parse_params_info
    start = _first_volume_base(v)
    base_name = view_get(v, "baseName", start) if start is not None else view_get(v, "baseName")
    has_overlay = not is_empty(view_get(v, "currentOverlay"))
    dims = [int(d) for d in np.ravel(view_get(v, "scanDims"))]
    info = [
        ["baseName", put_on_top_of_list(base_name, list(view_get(v, "baseNames") or [])),
         "type=popupmenu", "Choose which base to find voxel on"],
        ["baseOrientation", list(SLICE_ORIENTATIONS), "type=popupmenu",
         "Choose which slice orientation to view voxel in"],
        ["x", float(x), "incdec=[-1 1]", "round=1", f"minmax=[1 {dims[0]}]",
         "Choose X coordinate to look for"],
        ["y", float(y), "incdec=[-1 1]", "round=1", f"minmax=[1 {dims[1]}]",
         "Choose Y coordinate to look for"],
        ["s", float(s), "incdec=[-1 1]", "round=1", f"minmax=[1 {dims[2]}]",
         "Choose S coordinate to look for"],
        ["color", color_names(), "type=popupmenu", "Choose color to display voxel in"],
        ["maxSearchRadius", 5.0, "type=numeric",
         "If there is no exact match, then will display the closest voxel within this search "
         "radius. Set smaller to force only display of more exact matches. Set higher if you "
         "want to allow matches that are farther away."],
        ["continuousMode", start is not None, "type=checkbox",
         "Opens another window with your anatomy that will be continuously update with the "
         "position as you move your mouse over points in the viewer"],
    ]
    if has_overlay:
        info += [["dispOverlay", False, "type=checkbox",
                  "Sets whether to display the current overlay in continuousMode",
                  "contingent=continuousMode"],
                 ["overlayAlpha", 1.0, "type=numeric", "minmax=[0 1]", "incdec=[-0.1 0.1]",
                  "Sets whether to display the current overlay in continuousMode",
                  "contingent=continuousMode"]]
    return info, defaults_of(parse_params_info(info)), start


def search_for_voxel(v, overlay_num, scan, x, y, s, roi=None, shift_down=False):
    """The interrogator (``searchForVoxel(v,overlayNum,scan,x,y,s,roi)``): starts continuous mode
    when there is a volume base and opens 'Look for voxel' for the clicked scan voxel; OK runs
    :func:`search_for_voxel_apply`, Cancel redraws without marks, both end continuous mode.
    Returns None while the dialog is up; without a GUI the dialog answers with its defaults and
    this returns the search's :class:`SearchResult`.

    The dialog's callback, as MATLAB's two: ticking or unticking continuousMode starts or ends
    continuous mode (continuousModeCallback, the checkbox's own); any other change only updates
    the parameters of a running one (searchForVoxelCallback) -- so continuous mode that a click
    on the main image or closing its window ended stays ended while the box stays ticked."""
    from ..core.ui import report_error
    info, defaults, start = search_params_info(v, x, y, s)
    view_num = view_get(v, "viewNum")
    ticked = {"on": bool(defaults.get("continuousMode"))}

    def changed(params):                 # continuousModeCallback + searchForVoxelCallback
        try:
            on = bool(params.get("continuousMode"))
            if on != ticked["on"]:
                ticked["on"] = on
                if on:
                    continuous_mode_start(v, params)
                else:
                    continuous_mode_end()
            update_continuous_mode_params(v, params)
        except Exception as e:  # noqa: BLE001  (in a Qt callback: report, don't raise)
            report_error(e, title="searchForVoxel")

    def ok(params):
        continuous_mode_end()
        try:
            search_for_voxel_apply(v, params)
        except Exception as e:  # noqa: BLE001
            report_error(e, title="searchForVoxel")

    def cancel():                        # MATLAB: refresh, to remove any marked voxel
        continuous_mode_end()
        mainimage.clear_marks(v)
        mlr.refresh_display(view_num)

    if start is not None:
        continuous_mode_start(v, defaults)
    dialog = mlr.ui.params_dialog(DIALOG_TITLE, info, defaults, callback=changed,
                                  ok_callback=ok, cancel_callback=cancel, modal=False)
    if dialog is None:                   # no GUI: a modal dialog's answer, its defaults
        continuous_mode_end()
        return search_for_voxel_apply(v, defaults)
    return None


# ----------------------------------------------------------------------------------------------
# after OK: switch base, orientation and slice; mark the voxel
# ----------------------------------------------------------------------------------------------
def _curslice_base_coords(v):
    """refreshMLRDisplay's cursliceBaseCoords for the view as it is now (the window redraws later):
    computed by render.display -- refresh_display sets it on the view, as MATLAB's does; in the
    multi-axis display, where MATLAB leaves it stale, the slice of the current orientation."""
    from ..render.display import disp_base, refresh_display
    base_num = view_get(v, "currentBase")
    multi = view_get(v, "baseMultiAxis")
    if _num(view_get(v, "baseType"), -1) == 0 and not is_empty(multi) and _num(multi) > 0:
        return disp_base(v, base_num).cursliceBaseCoords
    refresh_display(v)
    return view_get(v, "cursliceBaseCoords")


def search_for_voxel_apply(v, params) -> SearchResult:
    """What searchForVoxel does after OK (searchForVoxel.m:64-135), for the dialog's ``params``:
    switch to ``baseName``; on a volume set ``baseOrientation`` (unless 'default') and the slice
    through the voxel if it exists; then mark, on the slice now displayed, the pixels whose
    rounded base coordinates are nearest the voxel (``round(inv(base2scan)*[x y s 1]')``), or warn
    when the nearest is farther than ``maxSearchRadius``; on a surface mark the nearest vertex
    (within the radius). The marks go to the next redraw (``mlr.refresh_display``). Returns the
    :class:`SearchResult`."""
    view_num = view_get(v, "viewNum")
    name = params["baseName"]
    if view_get(v, "baseName") != name:
        num = view_get(v, "baseNum", name)
        if is_empty(num):
            raise RuntimeError(f"(searchForVoxel) No base named {name}")
        view_set(v, "curBase", int(np.ravel(num)[0]))
    base_type = int(_num(view_get(v, "baseType"), 0))
    x, y, s = (_int(params[k]) for k in ("x", "y", "s"))
    radius = _num(params.get("maxSearchRadius"), 5.0)
    color = _color_rgb(params.get("color", "yellow"))
    if base_type == 0:
        orientation = params.get("baseOrientation", "default")
        if orientation != "default":
            # Fixed on purpose: MATLAB sets sliceOrientation to the list position minus 1
            # (axial 1, coronal 2, sagittal 3), but 1 is sagittal and 3 axial in viewSet; the
            # name sets what it says
            view_set(v, "sliceOrientation", orientation)
        slice_index = int(view_get(v, "baseSliceIndex"))
        slice_num = scan_to_base_voxel(v, x, y, s)[slice_index - 1]
        dims = np.ravel(view_get(v, "baseDims"))
        if 0 < slice_num <= dims[slice_index - 1]:
            view_set(v, "curSlice", int(slice_num))
    base_voxel = scan_to_base_voxel(v, x, y, s)
    bv = tuple(int(c) for c in base_voxel)
    if base_type <= 1:
        coords = _curslice_base_coords(v)
        if is_empty(coords):
            raise RuntimeError("(searchForVoxel) The displayed slice has no base coordinates")
        dmin, points = nearest_matches(match_distance(coords, base_voxel))
        if dmin > radius:
            mlr.warn("(searchForVoxel) No voxel within %f of searched for voxel. Closest voxel is "
                     "within a radius of %f" % (radius, dmin))
            mlr.refresh_display(view_num)
            return SearchResult(bv, None, None, dmin, False)
        mlr.disp("(searchForVoxel) Scan voxel [%i %i %i] projects to [%i %i %i] in %s. Displaying "
                 "%i voxels within a radius of %f." % (x, y, s, *bv, name, len(points), dmin))
        mainimage.mark_image(v, points=points, color=color, size=MARK_SIZE_2D,
                             owner="searchForVoxel")
        mlr.refresh_display(view_num)
        return SearchResult(bv, points, None, dmin, len(points) > 0)
    vertex, dmin = nearest_vertex(v, base_voxel)
    if vertex is None or dmin > radius:
        mlr.warn("(searchForVoxel) No voxel within %f of searched for voxel. Closest voxel is "
                 "within a radius of %f" % (radius, dmin))
        mlr.refresh_display(view_num)
        return SearchResult(bv, None, None, dmin, False)
    mlr.disp("(searchForVoxel) Scan voxel [%i %i %i] projects to [%i %i %i] in %s. Displaying "
             "vertex %i, %f from it." % (x, y, s, *bv, name, vertex + 1, dmin))
    mainimage.mark_image(v, vertices=[vertex], color=color, size=MARK_SIZE_SURFACE,
                         owner="searchForVoxel")
    mlr.refresh_display(view_num)
    return SearchResult(bv, None, vertex, dmin, True)


# ----------------------------------------------------------------------------------------------
# continuous mode (continuousModeStart / End / MouseMove, updateContinuousModeParams)
# ----------------------------------------------------------------------------------------------
@dataclass
class _ContinuousMode:
    """MATLAB's global gCMode."""
    view_num: int
    active: bool = False
    handle: object = None
    spec: Optional[FigureSpec] = None
    base_name: str = ""
    base_num: Optional[int] = None
    base2base: Optional[np.ndarray] = None
    from_base: object = None             # the current base base2base was computed from
    #                                      (_current_base_key)
    base_type: int = 0
    color: tuple = (1.0, 1.0, 0.0)
    orientation: int = 1
    base: Optional[np.ndarray] = None
    dims: tuple = ()
    base2overlay: Optional[np.ndarray] = None
    disp_overlay: bool = False
    overlay_alpha: float = 0.0
    last: object = None                  # what the window shows (to skip identical updates)


_cmode: Optional[_ContinuousMode] = None


def continuous_mode() -> Optional[_ContinuousMode]:
    """The running continuous mode (MATLAB's gCMode), or None."""
    return _cmode if _cmode is not None and _cmode.active else None


def continuous_mode_active() -> bool:
    return continuous_mode() is not None


def _view(view_num):
    if view_num is None or not (1 <= int(view_num) <= len(mlr.views)):
        return None
    return mlr.views[int(view_num) - 1]


def _blank_spec() -> FigureSpec:
    """continuousModeStart's figure: subplot(1,3,k) with axis off."""
    return FigureSpec(WINDOW_NAME, 1, 3, [Panel(0, k, axis_off=True) for k in range(3)])


def continuous_mode_start(v, params):
    """continuousModeStart: (unless running) take the parameters, open the window and install
    the mouse functions on the view's window -- moves update the slices, a click ends continuous
    mode. Returns the continuous mode.

    A running one is kept only if it is still whole: for this view, its window open and its
    mouse functions installed (the window drops them when Interrogate Overlay is turned off or
    on, plot/mainimage.py end_mouse_functions); otherwise it is ended and started again --
    MATLAB's would stay as it was. It becomes active only once its window exists; if opening it
    fails, nothing is left behind."""
    global _cmode
    cur = continuous_mode()
    if cur is not None:
        if cur.view_num == view_get(v, "viewNum") and cur.handle is not None \
                and not cur.handle.closed and mainimage.mouse_functions_owner(v) is cur:
            return cur
        continuous_mode_end(cur)
    cm = _ContinuousMode(view_num=view_get(v, "viewNum"))
    _cmode = cm
    try:
        update_continuous_mode_params(v, params)
        cm.spec = _blank_spec()
        cm.handle = mlr.ui.show_figure(cm.spec, name=WINDOW_NAME)
        cm.handle.on_close(lambda: continuous_mode_end(cm))     # the user closed the window
        mainimage.set_mouse_functions(v, move=lambda c: _mouse_move(cm, c),
                                      down=lambda c: continuous_mode_end(cm), owner=cm,
                                      end=lambda: continuous_mode_end(cm))
    except BaseException:
        cm.active = True                                      # (so that the end undoes it all)
        continuous_mode_end(cm)
        if _cmode is cm:
            _cmode = None
        raise
    cm.active = True
    return cm


def continuous_mode_end(cm=None):
    """continuousModeEnd: put the window's mouse handling back and close the continuous mode's
    window (nothing if it is not running)."""
    global _cmode
    cm = _cmode if cm is None else cm
    if cm is None or not cm.active:
        return
    cm.active = False
    v = _view(cm.view_num)
    if v is not None:
        mainimage.clear_mouse_functions(v, owner=cm)
    if cm.handle is not None and not cm.handle.closed:
        cm.handle.close()
    if _cmode is cm:
        _cmode = None


def update_continuous_mode_params(v, params):
    """updateContinuousModeParams: the chosen base (its number, base2base from the current base,
    type, data and dims, base2scan), colour, orientation and the overlay settings."""
    cm = _cmode
    if cm is None:
        return
    cm.base_name = params["baseName"]
    _resolve_base(cm, v)
    cm.color = _color_rgb(params.get("color", "yellow"))
    cm.orientation = SLICE_ORIENTATIONS.index(params.get("baseOrientation", "default")) + 1
    cm.disp_overlay = bool(params.get("dispOverlay", 0))
    cm.overlay_alpha = _num(params.get("overlayAlpha"), 0.0) if "dispOverlay" in params else 0.0
    cm.last = None                       # redraw at the next move


def _resolve_base(cm, v):
    """The chosen base, found by its name (``cm.base_name``) in the view now: its number, type,
    data and dims, base2scan, and base2base from the current base. A base no longer loaded has
    no number and no base2base (the window then says MATLAB's 'Could not compute xform...')."""
    num = view_get(v, "baseNum", cm.base_name)
    cm.base_num = None if is_empty(num) else int(np.ravel(num)[0])
    cm.from_base = _current_base_key(v)
    if cm.base_num is None:
        cm.base2base = cm.base = cm.base2overlay = None
        cm.base_type, cm.dims = 0, ()
    else:
        cm.base2base = view_get(v, "base2base", cm.base_num)
        cm.base_type = int(_num(view_get(v, "baseType", cm.base_num), 0))
        cm.base = view_get(v, "baseData", cm.base_num)
        cm.base2overlay = view_get(v, "base2scan", None, None, cm.base_num)
        cm.dims = () if cm.base is None else tuple(int(d) for d in np.shape(cm.base))
    cm.last = None


def _current_base_key(v):
    """What base2base depends on in the main window: its current base (number and name)."""
    return view_get(v, "curBase"), view_get(v, "baseName")


def _show(cm, spec, key):
    if cm.last == key:
        return
    cm.last = key
    cm.spec = spec
    if cm.handle is not None and not cm.handle.closed:
        cm.handle.update(spec)


def _mouse_move(cm, coords):
    """continuousModeMouseMove for the readout's coordinates ``coords`` (None off the image):
    the chosen base's three slices through the base voxel under the mouse
    (``base2base * [xBase yBase sBase 1]'``), or why not."""
    if not cm.active:
        return
    v = _view(cm.view_num)
    if v is None:
        return
    # the chosen base is found again by its name whenever the bases or the current base changed
    # (MATLAB keeps the number and the base2base of the base current when the parameters were
    # last set: after a base is deleted or the bases reordered the number names another base,
    # and base2base is wrong once the main window shows another base)
    num = view_get(v, "baseNum", cm.base_name)
    num = None if is_empty(num) else int(np.ravel(num)[0])
    if num != cm.base_num or _current_base_key(v) != cm.from_base \
            or (num is not None and view_get(v, "baseData", num) is not cm.base):
        _resolve_base(cm, v)
    if cm.base_type != 0 or is_empty(cm.base2base):
        msg = ("Could not compute xform to selected base - has base been aligned?"
               if is_empty(cm.base2base) else
               "Continuous mode not implemented for surface/flat maps")
        _show(cm, FigureSpec(WINDOW_NAME, 1, 3, [Panel(0, 0, title=msg, axis_off=True),
                                                 Panel(0, 1, axis_off=True),
                                                 Panel(0, 2, axis_off=True)]), ("message", msg))
        return
    base = None if coords is None else coords.get("base")
    if base is None:
        return
    base = np.asarray(base, dtype=float).ravel()[:3]
    if base.size < 3 or np.any(np.isnan(base)):
        return
    bc = (np.asarray(cm.base2base, dtype=float) @ np.r_[base, 1.0])[:3]
    dims = cm.dims
    if len(dims) >= 3 and all(1 <= bc[i] <= dims[i] for i in range(3)):
        k = tuple(int(c) for c in mround(bc))
        _show(cm, _slices_spec(cm, v, bc, k), ("slices", k))
    else:
        title = "Voxel: [%s] not found in base %s with dims [%s]" % (
            "".join("% 0.0f" % c for c in base), cm.base_name, "".join(" %i" % d for d in dims))
        old = cm.spec.panels if cm.spec is not None and len(cm.spec.panels) == 3 else \
            _blank_spec().panels
        first = Panel(0, 0, title=title, axis_off=True, image=old[0].image, traces=old[0].traces,
                      equal=old[0].equal)
        _show(cm, FigureSpec(WINDOW_NAME, 1, 3, [first, old[1], old[2]]), ("outside", title))


def _slices_spec(cm, v, bc, k) -> FigureSpec:
    """The three images (imagesc of the base, or with dispOverlay the base with the overlay on
    it) with the position marked, and 'BaseCoord: x y s' over the first."""
    d = cm.dims
    planes = ((3, k[2], (d[0], d[1]), lambda: cm.base[:, :, k[2] - 1], (bc[1], bc[0])),
              (2, k[1], (d[0], d[2]), lambda: cm.base[:, k[1] - 1, :], (bc[2], bc[0])),
              (1, k[0], (d[1], d[2]), lambda: cm.base[k[0] - 1, :, :], (bc[2], bc[1])))
    panels = []
    for col, (slice_index, slice_num, dims2, plane, (mx, my)) in enumerate(planes):
        img = _overlay_image(cm, v, slice_num, slice_index, dims2) if cm.disp_overlay else None
        if img is None:
            img = Image(np.asarray(plane(), dtype=float), cmap="gray")
        panels.append(Panel(0, col, image=img, equal=True,
                            traces=[Trace(np.array([mx]), np.array([my]), "points", cm.color)]))
    panels[0].title = "BaseCoord: %i %i %i" % k
    return FigureSpec(WINDOW_NAME, 1, 3, panels)


def _overlay_image(cm, v, slice_num, slice_index, dims2):
    """getBaseSlice + computeOverlay(...,alpha=1): the base slice scaled to its range, with the
    current overlay alpha-composited on it at overlayAlpha (the first overlay when several are
    showing -- MATLAB's sum then has a fourth dimension and image() fails); None when no overlay
    shows there (MATLAB fails on the missing alphaMap)."""
    from ..render.base import get_base_slice
    from ..render.overlay import compute_overlay
    im, _, coords_h = get_base_slice(v, slice_num, slice_index, 0.0, cm.base_num, cm.base_type)
    if im is None:
        return None
    o = compute_overlay(v, cm.base2overlay, coords_h, [dims2[0], dims2[1], 1], 1.0, cm.base_num)
    rgb = o.get("RGB")
    if rgb is None or is_empty(rgb) or o.get("alphaMap") is None:
        return None
    im = np.asarray(im, dtype=float)
    lo, hi = np.nanmin(im), np.nanmax(im)
    with np.errstate(divide="ignore", invalid="ignore"):
        gray = (im - lo) / (hi - lo)
    base_rgb = np.repeat(gray[:, :, None], 3, axis=2)
    rgb = np.asarray(rgb, dtype=float)
    rgb = rgb[:, :, :, 0] if rgb.ndim == 4 else rgb
    alpha = cm.overlay_alpha * np.asarray(o.alphaMap, dtype=float)
    return Image((1 - alpha) * base_rgb + alpha * rgb)
