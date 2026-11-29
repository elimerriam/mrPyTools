"""Edit > Overlay > Edit Overlay (``Edit/editOverlayGUImrParams.m``).

A modeless dialog that applies every edit immediately (colormap, range/clip, alpha overlay...);
Cancel puts the original overlay back. ``set many overlays`` copies the display settings to other
overlays of the analysis.
"""

from __future__ import annotations

import copy

import numpy as np

from ..core.colormaps import BUILTIN_COLORMAPS, TWO_ARG_COLORMAPS, make_colormap
from ..core.mlr import mlr
from ..core.mrinit import put_on_top_of_list
from ..core.prefs import get_pref
from ..core.selectinlist import select_in_list
from ..core.view import view_get, view_set
from ..io.matfile import is_empty
from ..mlab import as_row

__all__ = ["edit_overlay", "apply_overlay_params", "check_cmap_params", "set_many_overlays", "COLORMAP_TYPES"]

COLORMAP_TYPES = ["normal", "setRangeToMax", "setRangeToMaxAroundZero", "setRangeToMaxAcrossSlices",
                  "setRangeToMaxAcrossSlicesAndScans"]
COPIED_FIELDS = ("alpha", "alphaOverlayExponent", "interrogator", "clip", "colormap", "colormapType", "range",
                 "colorRange")


def check_cmap_params(params) -> bool:
    """checkCmapParams: validate range pairs (the dialog commits only complete, valid ranges)."""
    behaviour = get_pref("overlayRangeBehaviour")
    if behaviour == "Classic":
        r = np.ravel(params["overlayRange"])
        if r.size != 2 or r[1] - r[0] <= 0:
            mlr.warn("(editOverlayGUImrParams) Range values cannot be equal or decreasing.")
            return False
    else:
        cr, sr, cl = (np.ravel(params[k]) for k in ("overlayColorRange", "overlaySlidersRange", "overlayClipRange"))
        if cr.size != 2 or cr[1] - cr[0] <= 0:
            mlr.warn("(editOverlayGUImrParams) Color range values cannot be equal or decreasing.")
            return False
        if sr.size != 2 or sr[1] - sr[0] < 0:
            mlr.warn("(editOverlayGUImrParams) Sliders range cannot be decreasing.")
            return False
        if cl.size != 2 or np.any(cl < sr[0]) or np.any(cl > sr[1]):
            mlr.warn("(editOverlayGUImrParams) Clip range must be within sliders range.")
            return False
    return True


def apply_overlay_params(v, params, original_colormap):
    """mrCmapCallback: build the overlay from the dialog values, install it and refresh."""
    if not check_cmap_params(params):
        return False
    analysis = view_get(v, "currentAnalysis")
    overlay_num = view_get(v, "currentOverlay", analysis)
    new = copy.deepcopy(view_get(v, "overlay", overlay_num, analysis))
    new.colormap = original_colormap
    new.interrogator = params["interrogator"]
    new.type = params["overlayType"]
    if get_pref("overlayRangeBehaviour") == "Classic":
        new.range = as_row(params["overlayRange"])
        new.colorRange = as_row(params["overlayRange"])
        new.clip = as_row(params["overlayClip"])
    else:
        new.range = as_row(params["overlaySlidersRange"])
        new.colorRange = as_row(params["overlayColorRange"])
        new.clip = as_row(params["overlayClipRange"])
    name = params["overlayCmap"]
    if name != "default":
        cm = make_colormap(name, params["numColors"], params["numGrays"])
        if cm is not None:
            new.colormap = cm
    if params.get("userDefinedCmap"):
        mlr.warn("(editOverlay) user defined colormap functions are MATLAB functions and cannot be called; "
                 "use one of the listed colormaps")
    if params["flipColormap"]:
        new.colormap = np.flipud(np.asarray(new.colormap))
    if params["shiftColormap"]:
        new.colormap = np.roll(np.asarray(new.colormap), int(params["shiftColormap"]), axis=0)
    new.colormapType = params["overlayColormapType"]
    new.alphaOverlay = "" if params["alphaOverlay"] == "none" else params["alphaOverlay"]
    new.alphaOverlayExponent = float(params["alphaOverlayExponent"])
    view_set(v, "newOverlay", new)
    mlr.refresh_display(view_get(v, "viewNum"))
    return True


def set_many_overlays(v):
    """'Set many overlays' (editOverlayGUImrParams.m:342-373, mrCmapSetManyOverlaysCallback):
    the display settings of the current overlay (COPIED_FIELDS) copied to the overlays chosen in
    selectInList(thisView,'overlays','Select overlays to modify') -- 'All' when there are
    several, the current overlay ticked (core/selectinlist.py) --, then the current overlay set
    back. Returns True when overlays were changed."""
    cur_name = view_get(v, "overlayname", view_get(v, "curOverlay"))
    cur = view_get(v, "overlay", view_get(v, "curOverlay"))
    chosen = select_in_list(v, "overlays", "Select overlays to modify")
    if not chosen:
        return False
    changed = []
    for n in chosen:
        o = copy.deepcopy(view_get(v, "overlay", n))
        for k in COPIED_FIELDS:
            if k in cur:
                o[k] = copy.deepcopy(cur[k])
        changed.append(o)
    view_set(v, "newOverlay", changed)
    view_set(v, "curOverlay", view_get(v, "overlayNum", cur_name))
    mlr.refresh_display(view_get(v, "viewNum"))
    return True


def edit_overlay(v):
    """Open the Edit Overlay dialog for the current overlay (returns the dialog handle, or None)."""
    analysis = view_get(v, "currentAnalysis")
    if is_empty(analysis):
        mlr.warn("(editOverlayGUImrParams) No current analysis")
        return None
    overlay_num = view_get(v, "currentOverlay", analysis)
    if is_empty(overlay_num):
        mlr.warn("(editOverlayGUImrParams) No current overlay")
        return None
    if np.size(overlay_num) > 1:
        mlr.warn("(editOverlayGUImrParams) Not implemented for several overlays")
        return None
    overlay = copy.deepcopy(view_get(v, "overlay", overlay_num, analysis))
    original_colormap = copy.deepcopy(overlay.colormap)
    new_behaviour = get_pref("overlayRangeBehaviour") != "Classic"
    name = view_get(v, "overlayName", overlay_num, analysis)
    alpha = view_get(v, "alphaOverlay")
    alpha = "none" if is_empty(alpha) else alpha
    others = [n for n in ["none"] + list(view_get(v, "overlayNames") or []) if n != name]
    alpha_menu = put_on_top_of_list(alpha, others)
    ctype_menu = put_on_top_of_list(view_get(v, "overlayctype", overlay_num), COLORMAP_TYPES)
    cmaps = BUILTIN_COLORMAPS + TWO_ARG_COLORMAPS
    alt = view_get(v, "colormaps")
    if not is_empty(alt):
        cmaps = cmaps + [str(c) for c in (alt if isinstance(alt, (list, tuple)) else np.ravel(alt))]
    rng = view_get(v, "overlayRange", overlay_num, analysis)
    clip = view_get(v, "overlayClip", overlay_num, analysis)
    n_colors = np.shape(view_get(v, "overlaycmap", overlay_num))[0]
    info = [["overlayCmap", cmaps, "type=popupmenu", "List of possible colormaps"],
            ["userDefinedCmap", "", "A user defined colormap function (MATLAB only; not available here)"],
            ["numColors", float(n_colors), "first argument to the colormap function"],
            ["numGrays", 0.0, "second argument to the colormap function"],
            ["flipColormap", 0, "type=checkbox", "check this box to reverse the direction of the colormap"],
            ["shiftColormap", 0.0, "incdec=[-16 16]", "round=1",
             "shift the colormap -- this can be useful for retinotopy scans with circular colormaps"],
            ["overlayColormapType", ctype_menu, "type=popupmenu",
             "'normal' scales the colormap to the value specified by the colormap range; 'setRangeToMax' scales "
             "the colormap to the min and max of the displayed overlay slice and ignores the color range"]]
    defaults = {"overlayCmap": "default", "userDefinedCmap": "", "numColors": float(n_colors), "numGrays": 0.0,
                "flipColormap": 0, "shiftColormap": 0.0, "overlayColormapType": ctype_menu[0]}
    if not new_behaviour:
        info += [["overlayRange", as_row(rng),
                  "The lower and upper bounds on the clip slider, and of the colormap when overlayColormapType='normal'."],
                 ["overlayClip", as_row(clip),
                  "The lower and upper bounds beyond which the overlay is masked. If clip(1)>clip(2), then values "
                  "inside the clip range are masked."]]
        defaults.update(overlayRange=as_row(rng), overlayClip=as_row(clip))
    else:
        crng = view_get(v, "overlayColorRange", overlay_num, analysis)
        info += [["overlayColorRange", as_row(crng), "The lower and upper bounds of the colormap when overlayColormapType='normal'"],
                 ["overlayClipRange", as_row(clip), "The lower and upper bounds beyond which the overlay is masked. "
                                                   "These should be inside the sliders range."],
                 ["overlaySlidersRange", as_row(rng), "The lower and upper bounds on the clip sliders."],
                 ["setOverlaySlidersRange", 0, "type=pushbutton", "callback", _sliders_range_button(v, original_colormap),
                  "passParams=1", "buttonString=Set sliders range to overlay min/max",
                  "Sets the sliders range to the min/max values of this overlay across scans"]]
        defaults.update(overlayColorRange=as_row(crng), overlayClipRange=as_row(clip), overlaySlidersRange=as_row(rng))
    info += [["overlayType", view_get(v, "overlayType", overlay_num, analysis), "The type of overlay (ph, amp, co ..."],
             ["interrogator", view_get(v, "interrogator", overlay_num, analysis) or "",
              "Sets the overlay default interrogator function"],
             ["alphaOverlay", alpha_menu, "type=popupmenu", "The name of another overlay to use as an alpha map."],
             ["alphaOverlayExponent", float(view_get(v, "alphaOverlayExponent") or 1), "incdec=[-0.1 0.1]",
              "Exponent applied to the alpha overlay: alpha = alpha.^alphaOverlayExponent"],
             ["setManyOverlays", 0, "type=pushbutton", "callback", lambda: set_many_overlays(v),
              "buttonString=Set many overlays",
              "Set many overlays to have the same settings as the current overlay. This cannot be cancelled."]]
    defaults.update(overlayType=view_get(v, "overlayType", overlay_num, analysis),
                    interrogator=view_get(v, "interrogator", overlay_num, analysis) or "", alphaOverlay=alpha_menu[0],
                    alphaOverlayExponent=float(view_get(v, "alphaOverlayExponent") or 1))

    def callback(params):
        apply_overlay_params(v, params, original_colormap)

    def cancel():                                  # mrCmapParamsCancel: put the original overlay back
        view_set(v, "newOverlay", overlay)
        mlr.refresh_display(view_get(v, "viewNum"))

    return mlr.params_dialog("Edit overlay parameters", info, defaults, callback=callback, cancel_callback=cancel,
                             modal=False)


def _sliders_range_button(v, original_colormap):
    def fn(params):
        lo = np.floor(float(view_get(v, "minOverlayData")) * 1e6) / 1e6
        hi = np.ceil(float(view_get(v, "maxOverlayData")) * 1e6) / 1e6
        cur = np.ravel(params["overlaySlidersRange"])
        if np.all(np.abs(cur - [lo, hi]) < 5e-7):
            mlr.warn("(editOverlayGUImrParams) Sliders range is already set to min/max")
            return
        clip = np.ravel(params["overlayClipRange"]).copy()
        clip[0], clip[1] = max(clip[0], lo), min(clip[1], hi)
        new = dict(params, overlaySlidersRange=as_row([lo, hi]), overlayClipRange=as_row(clip))
        apply_overlay_params(v, new, original_colormap)
    return fn
