"""The mlrAnatomy plugin adds the following base anatomy display features: - Multiple base
display (e.g. surface overlayd on 3D view of volume slices) - 3D Fascicle display - reslicing of
volumes in any plane - display of surface intersection with volume slice

(The paragraph above is MATLAB's ``mlrAnatomyPlugin('help')``, which Edit > Select Plugins
shows.) A port of mrLoadRet/Plugin/mlrAnatomy/mlrAnatomyPlugin.m, line by line:

* **The panel** 'Multiple base display' (size 0.5), added to each view whose window opens
  (:func:`install`, MATLAB's ``mlrAnatomyPlugin('install', v)``; core/panels.py is the
  Qt-free model the window draws): a popup of the surface bases (multiBaseListbox), checkboxes
  MultiDisplay and Contours (``baseMultiDisplay`` / ``baseMultiDisplayContours``: the base drawn
  with the current surface or a volume's multi-axis 3-D view, its contours on volume slices --
  render/multibase.py, render/surfcontours.py), Alpha (slider and edit box: ``baseAlpha``), a
  base Overlay colour ('none' and color2RGB's names: ``baseOverlay``) and its Overlay Alpha
  (``baseOverlayAlpha``), and for a plane base its rotation about X, Y or Z (0-360 degrees) and
  its centre's shift along X, Y or Z (-100 to 100 voxels). The viewSet callbacks 'baseChange'
  and 'curBaseChange' (:func:`mlr_anatomy_base_change`) keep the popup listing the view's
  surfaces and the controls showing the selected one.
* **File > Base anatomy > Make plane** (:func:`mlr_anatomy_make_plane_base`): a plane base -- a
  surface base whose vertices are a grid through a volume anatomy (the largest one, or one
  chosen in a dialog), its data that volume resliced (interp3, linear, 0 outside:
  :func:`calc_plane_coords`). The plane keeps the volume's data as ``plane.canonical`` -- the
  same array, not a copy (MATLAB's is copy-on-write) --, which is saved with the base (File >
  Base anatomy > Save writes it into the base's .mat; mrLastView.mat holds it too: ~180 MB as
  double for the example session's anat01_mr_0050, 224 x 320 x 320 voxels as loadAnat orients
  it, as MATLAB saves it). On that volume Make plane takes ~15 ms, a rotation ~10 ms.
* **File > ROI > Import Freesurfer Label**: roi/fslabel.py (MATLAB's plugin item only prints
  'Not yet implemented'; here it runs mrUtilities' mlrImportFreesurferLabel).

Not ported: the fascicle controls (mrLoadRet/PluginAlt/mlrLife makes fascicle bases, base type
3; MATLAB shows those controls for a base with ``fascicles``): such a base is listed in the
popup, as MATLAB lists base type 3, and loads and saves with its ``fascicles`` unchanged.
Deviations and quirks kept: docs/differences.md, "mlrAnatomy plugin and FreeSurfer label import".

The functions keep MATLAB's names in snake case; a control's callback is called as
``fn(view, control, *extra)`` (core/panels.py), MATLAB's ``fn(hObject, eventdata, ...)``.
"""

from __future__ import annotations

import numpy as np

from ..core.mlr import mlr
from ..core.panels import adjust_gui, sprintf_i
from ..core.view import view_get, view_set, view_set_tf
from ..io.matfile import MatStruct, is_empty
from ..mlab import mround
from .registry import MenuCommand, register_command, register_view_install

__all__ = ["HELP", "PANEL", "mlr_anatomy_plugin", "install", "register",
           "mlr_anatomy_base_change", "multi_base_listbox_select", "multi_base_checkbox",
           "multi_base_alpha", "multi_base_overlay", "multi_base_overlay_alpha",
           "mlr_anatomy_get_selected_base", "mlr_anatomy_rotate_around", "mlr_anatomy_center",
           "plane_dialog_list", "mlr_anatomy_make_plane_base", "make_plane_base",
           "calc_plane_coords", "ROTATE_CONTROLS", "CENTER_CONTROLS"]

#: mlrAnatomyPlugin('help') (mlrAnatomyPlugin.m:97-101)
HELP = ("The mlrAnatomy plugin adds the following base anatomy display features:"
        "     - Multiple base display (e.g. surface overlayd on 3D view of volume slices)"
        "     - 3D Fascicle display"
        "     - reslicing of volumes in any plane"
        "     - display of surface intersection with volume slice")
#: the panel's name
PANEL = "Multiple base display"
#: the plane's rotation controls and its centre's (shown for a plane base only)
ROTATE_CONTROLS = ("mlrAnatomyRotateAroundText", "mlrAnatomyRotateAroundX",
                   "mlrAnatomyRotateAroundY", "mlrAnatomyRotateAroundZ",
                   "mlrAnatomyRotateAroundSlider", "mlrAnatomyRotateAroundEdit")
CENTER_CONTROLS = ("mlrAnatomyCenterText", "mlrAnatomyCenterX", "mlrAnatomyCenterY",
                   "mlrAnatomyCenterZ", "mlrAnatomyCenterSlider", "mlrAnatomyCenterEdit")


# ----------------------------------------------------------------------------------------------
# small MATLAB helpers
# ----------------------------------------------------------------------------------------------
def _num(x, default=None):
    if is_empty(x):
        return default
    return float(np.ravel(np.asarray(x, dtype=float))[0])


def _true(x) -> bool:
    """MATLAB ``if x`` for a control's Value: non-empty and non-zero."""
    if x is None:
        return False
    return bool(np.all(np.asarray(x, dtype=float) != 0)) and np.size(x) > 0


def _items(s) -> list:
    """A control's String as a list of items (MATLAB's cell; a lone text is one item)."""
    if s is None:
        return []
    return [s] if isinstance(s, str) else list(s)


def _selected(names, value):
    """``~isempty(v) && v >= 1 && v <= length(names)``: the 1-based item, or None."""
    if value is None or isinstance(value, tuple):
        return None
    if not (1 <= value <= len(names)):
        return None
    return int(value)


def _str2num(s, mr=False):
    """The number in an edit box's text: MATLAB's str2num (the Alpha boxes) or, with ``mr``,
    mrStr2num (the plane's boxes, which do not evaluate a word naming a function: 'pi' is not a
    number there, 'pi/4' is) -- core/mlrutil.py. None when the text is not one number (MATLAB:
    [] -- several numbers give a vector, on which MATLAB's callbacks fail)."""
    from ..core.mlrutil import mr_str2num, str2num
    x = (mr_str2num if mr else str2num)(s) if isinstance(s, str) else None
    if x is None or np.size(x) != 1:
        return None
    return float(np.ravel(np.asarray(x, dtype=float))[0])


def _put_on_top_of_list(top, items) -> list:
    """putOnTopOfList: ``top`` first, then the items not equal to it."""
    return [top] + [x for x in items if x != top]


def _set(v, tag, prop, value):
    adjust_gui(v, "set", tag, prop, value)


def _get(v, tag):
    return adjust_gui(v, "get", tag)


def _base_type(v, b) -> float:
    """viewGet(v,'baseType',b) as a number (isbase stores a logical for volumes and flats)."""
    return _num(view_get(v, "baseType", b), 0.0)


# ----------------------------------------------------------------------------------------------
# install
# ----------------------------------------------------------------------------------------------
def mlr_anatomy_plugin(action, v=None):
    """``mlrAnatomyPlugin(action, v)``: 'install' / 'i' installs the plugin on the view
    (:func:`install`), 'help' / 'h' / '?' returns :data:`HELP`."""
    if action in ("install", "i"):
        return install(v)
    if action in ("help", "h", "?"):
        return HELP
    mlr.disp(f"(mlrAnatomyPlugin) Unknown command {action}")
    return None


def install(v):
    """mlrAnatomyPlugin('install', v) (mlrAnatomyPlugin.m:18-94): the panel 'Multiple base
    display' and its controls, as MATLAB creates them (the fascicle controls left out), and the
    viewSet callbacks 'baseChange' and 'curBaseChange'. Its two menu items are registrations
    (:func:`register`, made when the module is imported). The GUI runs this for its view
    (core/lastview.py mr_open_window, through plugins/registry.py run_view_installs); a script
    calls it itself. Returns True (MATLAB's retval)."""
    from ..core.view import View
    if not isinstance(v, View):
        mlr.disp("(mlrAnatomyPlugin) Need a valid view to install plugin")
        return None
    P = PANEL
    # a panel for the controls that display several bases at once
    adjust_gui(v, "add", "panel", P, .5)
    # the popup with the names of the bases
    adjust_gui(v, "add", "control", "multiBaseListbox", "panel", P, "style", "popupmenu",
               "position", [0.01, 0.92, 0.98, 0.07], "Callback", multi_base_listbox_select,
               "String", ["empty"], "Value", 1)
    # checkboxes for multi base viewing and multi base contours
    adjust_gui(v, "add", "control", "multiBaseCheckbox", "panel", P, "style", "checkbox",
               "position", [0.01, 0.84, 0.48, 0.07], "String", "MultiDisplay",
               "Callback", (multi_base_checkbox, "base"))
    adjust_gui(v, "add", "control", "multiBaseContoursCheckbox", "panel", P, "style", "checkbox",
               "position", [0.51, 0.84, 0.48, 0.07], "String", "Contours",
               "Callback", (multi_base_checkbox, "contours"))
    # alpha: slider and edit box
    adjust_gui(v, "add", "control", "multiBaseAlphaText", "panel", P, "style", "text",
               "position", [0.01, 0.76, 0.2, 0.07], "String", "Alpha")
    adjust_gui(v, "add", "control", "multiBaseAlphaSlider", "panel", P, "style", "slider",
               "position", [0.22, 0.76, 0.57, 0.07], "String", "Alpha",
               "SliderStep", [0.1, 0.25], "Callback", multi_base_alpha)
    adjust_gui(v, "add", "control", "multiBaseAlphaEdit", "panel", P, "style", "edit",
               "position", [0.8, 0.76, 0.19, 0.07], "Callback", multi_base_alpha)
    # the base's overlay colour (color2RGB's names)
    from ..core.colormaps import color_names
    colors = ["none"] + color_names()
    adjust_gui(v, "add", "control", "multiBaseOverlayText", "panel", P, "style", "text",
               "position", [0.01, 0.68, 0.2, 0.07], "String", "Overlay")
    adjust_gui(v, "add", "control", "multiBaseOverlay", "panel", P, "style", "popup",
               "position", [0.22, 0.68, 0.72, 0.07], "String", colors,
               "Callback", multi_base_overlay)
    # its alpha
    adjust_gui(v, "add", "control", "multiBaseOverlayAlphaText", "panel", P, "style", "text",
               "position", [0.01, 0.6, 0.2, 0.07], "String", "Overlay Alpha")
    adjust_gui(v, "add", "control", "multiBaseOverlayAlphaSlider", "panel", P, "style", "slider",
               "position", [0.22, 0.6, 0.57, 0.07], "String", "Alpha",
               "SliderStep", [0.1, 0.25], "Callback", multi_base_overlay_alpha)
    adjust_gui(v, "add", "control", "multiBaseOverlayAlphaEdit", "panel", P, "style", "edit",
               "position", [0.8, 0.6, 0.19, 0.07], "Callback", multi_base_overlay_alpha)
    # (the fascicle controls, mlrAnatomyPlugin.m:47-59: not ported)
    # the plane's rotation
    adjust_gui(v, "add", "control", "mlrAnatomyRotateAroundText", "panel", P, "style", "text",
               "position", [0.01, 0.48, 0.2, 0.07], "String", "Rotate around", "Visible", "off")
    for tag, x, label in (("mlrAnatomyRotateAroundX", 0.22, "X"),
                          ("mlrAnatomyRotateAroundY", 0.42, "Y"),
                          ("mlrAnatomyRotateAroundZ", 0.62, "Z")):
        adjust_gui(v, "add", "control", tag, "panel", P, "style", "radio",
                   "position", [x, 0.52, 0.15, 0.07], "String", label,
                   "Callback", mlr_anatomy_rotate_around, "Visible", "off")
    adjust_gui(v, "add", "control", "mlrAnatomyRotateAroundSlider", "panel", P, "style", "slider",
               "position", [0.22, 0.44, 0.57, 0.07], "String", "Rotate",
               "SliderStep", np.array([1.0, 15.0]) / 360, "Callback", mlr_anatomy_rotate_around,
               "Max", 360, "Min", 0, "Visible", "off")
    adjust_gui(v, "add", "control", "mlrAnatomyRotateAroundEdit", "panel", P, "style", "edit",
               "position", [0.8, 0.44, 0.19, 0.07], "Callback", mlr_anatomy_rotate_around,
               "Visible", "off")
    # the plane's centre
    adjust_gui(v, "add", "control", "mlrAnatomyCenterText", "panel", P, "style", "text",
               "position", [0.01, 0.3, 0.2, 0.07], "String", "Center", "Visible", "off")
    for tag, x, label in (("mlrAnatomyCenterX", 0.22, "X"), ("mlrAnatomyCenterY", 0.42, "Y"),
                          ("mlrAnatomyCenterZ", 0.62, "Z")):
        adjust_gui(v, "add", "control", tag, "panel", P, "style", "radio",
                   "position", [x, 0.36, 0.15, 0.07], "String", label,
                   "Callback", mlr_anatomy_center, "Visible", "off")
    adjust_gui(v, "add", "control", "mlrAnatomyCenterSlider", "panel", P, "style", "slider",
               "position", [0.22, 0.28, 0.57, 0.07], "String", "Rotate",
               "SliderStep", np.array([1.0, 10.0]) / 200, "Callback", mlr_anatomy_center,
               "Max", 100, "Min", -100, "Visible", "off")
    adjust_gui(v, "add", "control", "mlrAnatomyCenterEdit", "panel", P, "style", "edit",
               "position", [0.8, 0.28, 0.19, 0.07], "Callback", mlr_anatomy_center,
               "Visible", "off")
    # (the ROI listbox, :78, is commented out in MATLAB)
    # the callbacks that keep the popup listing the bases, also when the current base changes
    view_set(v, "callback", "baseChange", mlr_anatomy_base_change)
    view_set(v, "callback", "curBaseChange", mlr_anatomy_base_change)
    return True


# ----------------------------------------------------------------------------------------------
# the callbacks
# ----------------------------------------------------------------------------------------------
def mlr_anatomy_base_change(v):
    """mlrAnatomyBaseChange (mlrAnatomyPlugin.m:109-173), the viewSet 'baseChange' /
    'curBaseChange' callback: the popup lists the surface bases (MATLAB quirk: base type 3 too,
    the fascicle bases of mlrLife), keeps the one selected if it is still there (else the
    first), and multiBaseListboxSelect shows its settings; 'empty' when there is none."""
    base_listbox = _get(v, "multiBaseListbox")
    if base_listbox is None:
        return v                    # (a view without the plugin's panel)
    base_names = view_get(v, "baseNames")
    if is_empty(base_names):
        base_listbox.set("String", ["empty"])
        base_listbox.set("Value", 1)
        return v
    # (MATLAB also reads curBase, baseType and baseName here, and uses none of them)
    names = _items(base_listbox.get("String"))
    sel = _selected(names, base_listbox.get("Value"))
    selected_name = names[sel - 1] if sel is not None else ""
    n = int(view_get(v, "numBase") or 0)
    base_type = [_base_type(v, i) for i in range(1, n + 1)]
    # the surfaces (MATLAB quirk: and base type 3)
    base_names = [name for name, t in zip(base_names, base_type) if t in (2.0, 3.0)]
    if not base_names:
        base_listbox.set("String", ["empty"])
        base_listbox.set("Value", 1)
        return v
    base_listbox.set("String", base_names)
    hits = [i + 1 for i, name in enumerate(base_names) if name == selected_name]
    base_listbox.set("Value", hits[0] if hits else 1)
    multi_base_listbox_select(v, base_listbox)
    return v


def multi_base_listbox_select(v, control):
    """multiBaseListboxSelect (mlrAnatomyPlugin.m:178-320), the popup's callback: show the
    selected base's settings -- the plane controls for a plane base (rotation about X and the
    centre's X shift selected), MultiDisplay, Contours, Alpha, Overlay (a colour name not in the
    popup is added to it) and Overlay Alpha."""
    names = _items(control.get("String"))
    sel = _selected(names, control.get("Value"))
    if sel is None or names[sel - 1] == "empty":
        return
    base_num = view_get(v, "baseNum", names[sel - 1])
    base = view_get(v, "base", base_num)
    if base is None:
        return                      # (Fixed: MATLAB errors on base.fascicles of [])
    # (the fascicle controls, :198-237: not ported)
    plane = base.get("plane")
    if is_empty(plane):
        # not a plane: hide the plane controls
        for tag in ROTATE_CONTROLS + CENTER_CONTROLS:
            _set(v, tag, "Visible", "off")
    else:
        for tag in ROTATE_CONTROLS:
            _set(v, tag, "Visible", "on")
        # the radio buttons default to x
        _set(v, "mlrAnatomyRotateAroundX", "Value", 1)
        _set(v, "mlrAnatomyRotateAroundY", "Value", 0)
        _set(v, "mlrAnatomyRotateAroundZ", "Value", 0)
        _set(v, "mlrAnatomyRotateAroundSlider", "Value", plane.xRot)
        _set(v, "mlrAnatomyRotateAroundEdit", "String", "%0.1f" % _num(plane.xRot, 0.0))
        for tag in CENTER_CONTROLS:
            _set(v, tag, "Visible", "on")
        _set(v, "mlrAnatomyCenterX", "Value", 1)
        _set(v, "mlrAnatomyCenterY", "Value", 0)
        _set(v, "mlrAnatomyCenterZ", "Value", 0)
        _set(v, "mlrAnatomyCenterSlider", "Value", plane.x)
        _set(v, "mlrAnatomyCenterEdit", "String", "%0.1f" % _num(plane.x, 0.0))
    _set(v, "multiBaseCheckbox", "Value", base.get("multiDisplay"))
    _set(v, "multiBaseContoursCheckbox", "Value", base.get("multiDisplayContours"))
    alpha = 1.0 if is_empty(base.get("alpha")) else base.alpha
    _set(v, "multiBaseAlphaSlider", "Value", alpha)
    _set(v, "multiBaseAlphaEdit", "String", alpha)
    overlay_alpha = 1.0 if is_empty(base.get("overlayAlpha")) else base.overlayAlpha
    _set(v, "multiBaseOverlayAlphaSlider", "Value", overlay_alpha)
    _set(v, "multiBaseOverlayAlphaEdit", "String", overlay_alpha)
    # a base overlay given as a string is usually a colour name (color2RGB's, in the popup)
    overlay = base.get("overlay")
    if is_empty(overlay) or not isinstance(overlay, str):
        overlay = "none"
    multi_base_overlay_control = _get(v, "multiBaseOverlay")
    base_color_names = _items(multi_base_overlay_control.get("String"))
    match = [i + 1 for i, name in enumerate(base_color_names) if name == overlay]
    if match:
        multi_base_overlay_control.set("Value", match[0])
    else:
        # add the name if it is not there yet
        base_color_names.append(overlay)
        multi_base_overlay_control.set("String", base_color_names)
        multi_base_overlay_control.set("Value", len(base_color_names))


def _selected_base_num(v):
    """The base the popup selects: ``(True, baseNum)`` -- baseNum None for 'empty' -- or
    ``(False, None)`` when the popup selects nothing (MATLAB's validation of selectedVal)."""
    listbox = _get(v, "multiBaseListbox")
    if listbox is None:
        return False, None
    names = _items(listbox.get("String"))
    sel = _selected(names, listbox.get("Value"))
    if sel is None:
        return False, None
    return True, view_get(v, "baseNum", names[sel - 1])


def multi_base_checkbox(v, control, option):
    """multiBaseCheckbox (mlrAnatomyPlugin.m:325-351): the MultiDisplay ('base') and Contours
    ('contours') checkboxes set baseMultiDisplay / baseMultiDisplayContours of the selected base
    to the box's Value, then redraw."""
    ok, base_num = _selected_base_num(v)
    if not ok:
        return
    if option == "base":
        view_set(v, "baseMultiDisplay", control.get("Value"), base_num)
    elif option == "contours":
        view_set(v, "baseMultiDisplayContours", control.get("Value"), base_num)
    mlr.refresh_display(v.view_num)


def _alpha_callback(v, control, base_num, field, slider_tag, edit_tag):
    """multiBaseAlpha's and multiBaseOverlayAlpha's common part (mlrAnatomyPlugin.m:371-404,
    :449-484): the value from the edit box (str2num) or the slider (rounded to 1/100); one
    between 0 and 1 is set and shown in the other control, anything else puts the base's value
    back into the control that was changed."""
    is_edit = control.get("Style") == "edit"
    if is_edit:
        value = _str2num(control.get("String"))
    else:
        value = control.get("Value")
        value = None if value is None or isinstance(value, tuple) else \
            float(mround(value * 100)) / 100
    if value is not None and 0 <= value <= 1:
        view_set(v, field, value, base_num)
        if is_edit:
            _set(v, slider_tag, "Value", value)
        else:
            _set(v, edit_tag, "String", value)
        mlr.refresh_display(v.view_num)
    else:
        value = view_get(v, field, base_num)        # bad value: reset
        if is_edit:
            control.set("String", value)
        else:
            control.set("Value", value)


def multi_base_alpha(v, control):
    """multiBaseAlpha (mlrAnatomyPlugin.m:356-405): the Alpha slider and edit box set the
    selected base's baseAlpha."""
    ok, base_num = _selected_base_num(v)
    if not ok:
        return
    _alpha_callback(v, control, base_num, "baseAlpha", "multiBaseAlphaSlider",
                    "multiBaseAlphaEdit")


def multi_base_overlay(v, control):
    """multiBaseOverlay (mlrAnatomyPlugin.m:410-435): the Overlay popup sets the selected base's
    baseOverlay to the colour chosen ('none': [])."""
    ok, base_num = _selected_base_num(v)
    if not ok:
        return
    colors = _items(control.get("String"))
    k = _selected(colors, control.get("Value"))
    if k is None:
        return                      # (Fixed: MATLAB's baseColors{Value} would error)
    base_color = colors[k - 1]
    if base_color == "none":
        base_color = None
    view_set(v, "baseOverlay", base_color, base_num)
    mlr.refresh_display(v.view_num)


def multi_base_overlay_alpha(v, control):
    """multiBaseOverlayAlpha (mlrAnatomyPlugin.m:440-484): the Overlay Alpha slider and edit box
    set the selected base's baseOverlayAlpha."""
    b, base_num = mlr_anatomy_get_selected_base(v)
    if b is None:
        return
    _alpha_callback(v, control, base_num, "baseOverlayAlpha", "multiBaseOverlayAlphaSlider",
                    "multiBaseOverlayAlphaEdit")


def mlr_anatomy_get_selected_base(v):
    """mlrAnatomyGetSelectedBase (mlrAnatomyPlugin.m:1409-1429): ``(base, baseNum)`` of the base
    the popup selects, or ``(None, None)``."""
    listbox = _get(v, "multiBaseListbox")
    if listbox is None:
        return None, None
    names = _items(listbox.get("String"))
    sel = _selected(names, listbox.get("Value"))
    selected_name = names[sel - 1] if sel is not None else ""
    base_num = view_get(v, "baseNum", selected_name)
    if is_empty(base_num):
        return None, None
    return view_get(v, "base", base_num), base_num


def _plane_callback(v, control, tags, fields, limits, radio_format):
    """mlrAnatomyRotateAround's and mlrAnatomyCenter's common part (mlrAnatomyPlugin.m:664-742,
    :747-825). ``tags``: the X, Y, Z radio buttons, the slider and the edit box; ``fields``: the
    plane's fields for X, Y and Z; ``limits``: the edit box's clip; ``radio_format``: how a
    radio button writes the value into the edit box.

    The controls change first, as MATLAB's do, also when the popup selects no plane (the plane
    controls stay on screen when the popup falls back to 'empty': mlrAnatomyBaseChange does not
    hide them then): a radio button makes itself the only one selected, the slider writes its
    rounded value into the edit box, the edit box sets the slider and its own text. Only then
    does MATLAB use the plane -- and fails without one (``b.plane`` of [], or calcPlaneCoords on
    a plane without its canonical): here nothing more happens (Fixed)."""
    h_x, h_y, h_z = (_get(v, t) for t in tags[:3])
    slider = _get(v, tags[3])
    b, base_num = mlr_anatomy_get_selected_base(v)
    has_plane = b is not None and not is_empty(b.get("plane"))
    plane = b.plane.copy(deep=False) if has_plane else None     # (b's fields are the stored base's)

    def axis_field():
        if _true(h_x.get("Value")):
            return fields[0]
        if _true(h_y.get("Value")):
            return fields[1]
        return fields[2]

    if any(control is h for h in (h_x, h_y, h_z)):
        # a radio button: select it, show its value in the edit box and the slider
        for h in (h_x, h_y, h_z):
            h.set("Value", 0)
        control.set("Value", 1)
        if plane is None:
            return                  # (Fixed: MATLAB's callback errors on b.plane here)
        val = plane[fields[0] if control is h_x else fields[1] if control is h_y else fields[2]]
        _set(v, tags[3], "Value", val)
        _set(v, tags[4], "String", radio_format(_num(val, 0.0)))
        return
    if control is slider:
        val = float(mround(control.get("Value")))
        _set(v, tags[4], "String", "%0.1f" % val)
    else:
        num = _str2num(control.get("String"), mr=True)
        if num is None:
            # Fixed: MATLAB goes on with [] (round of mrStr2num's []): the slider's Value becomes
            # [], the box '', and calcPlaneCoords fails. The box shows the plane's value again
            # (without a plane it keeps the entry)
            if plane is not None:
                _set(v, tags[4], "String", "%0.1f" % _num(plane[axis_field()], 0.0))
            return
        val = float(mround(num * 10)) / 10
        # min(max(lo,val),hi): MATLAB's max and min ignore a NaN
        val = float(np.fmin(np.fmax(limits[0], val), limits[1]))
        _set(v, tags[3], "Value", val)
        _set(v, tags[4], "String", "%0.1f" % val)
    if plane is None:
        return                      # (Fixed: MATLAB's calcPlaneCoords errors without a plane)
    plane[axis_field()] = val
    # recompute
    b = b.copy(deep=False)
    b.plane = plane
    b = calc_plane_coords(b)
    # reset the base and the caches
    view_set(v, "base", b, base_num)
    view_set(v, "baseCache", "clear", b.name)
    view_set(v, "overlayCache", "clear", b.name)
    view_set(v, "roiCache", "clear", b.name)
    mlr.refresh_display(v.view_num)


def mlr_anatomy_rotate_around(v, control):
    """mlrAnatomyRotateAround (mlrAnatomyPlugin.m:664-742): the plane's rotation. A radio button
    (X, Y, Z) selects the axis and shows its angle -- MATLAB quirk: written with '%i', so an
    angle typed with a decimal reads e.g. '1.250000e+01', where the slider and the edit box write
    '%0.1f' --; the slider (rounded to whole degrees) or the edit box (to 0.1, clipped to
    0-360) rotates the plane about that axis: calcPlaneCoords, viewSet 'base', the caches
    cleared, redrawn."""
    _plane_callback(v, control, ("mlrAnatomyRotateAroundX", "mlrAnatomyRotateAroundY",
                                 "mlrAnatomyRotateAroundZ", "mlrAnatomyRotateAroundSlider",
                                 "mlrAnatomyRotateAroundEdit"),
                    ("xRot", "yRot", "zRot"), (0.0, 360.0), sprintf_i)


def mlr_anatomy_center(v, control):
    """mlrAnatomyCenter (mlrAnatomyPlugin.m:747-825): the plane's centre, shifted along X, Y or
    Z (voxels of the volume; the edit box clips to -100..100), as the rotation."""
    _plane_callback(v, control, ("mlrAnatomyCenterX", "mlrAnatomyCenterY", "mlrAnatomyCenterZ",
                                 "mlrAnatomyCenterSlider", "mlrAnatomyCenterEdit"),
                    ("x", "y", "z"), (-100.0, 100.0), lambda val: "%0.1f" % val)


# ----------------------------------------------------------------------------------------------
# Make plane
# ----------------------------------------------------------------------------------------------
def plane_dialog_list(v) -> list:
    """The volume bases a plane can be made from, as mlrAnatomyMakePlaneBase's dialog lists them
    (mlrAnatomyPlugin.m:519-536): the one with the most voxels first (the first of them on a
    tie), then the others in base order. Empty without a volume base."""
    base_names, base_num_voxels = [], []
    for i in range(1, int(view_get(v, "numBase") or 0) + 1):
        if _base_type(v, i) == 0:
            base_names.append(view_get(v, "baseName", i))
            base_num_voxels.append(float(np.prod(np.ravel(view_get(v, "baseDims", i)))))
    if not base_names:
        return []
    max_index = int(np.argmax(base_num_voxels))
    return _put_on_top_of_list(base_names[max_index], base_names)


def mlr_anatomy_make_plane_base(v):
    """File > Base anatomy > Make plane (mlrAnatomyMakePlaneBase, mlrAnatomyPlugin.m:514-581):
    a plane base through a volume anatomy -- the one with the most voxels, or the one chosen in
    the dialog 'Choose base to make plane from' when the view has several volumes --, installed
    with viewSet 'newBase' (it becomes the current base) and drawn. Returns the installed base,
    or None (no volume base: MATLAB's warning; the dialog cancelled; newBase refused)."""
    base_names = plane_dialog_list(v)
    if not base_names:
        mlr.warn("(mlrAnatomyMakePlaneBase) Could not find any volume anatomies to make a plane "
                 "base from.")
        return None
    if len(base_names) > 1:
        params_info = [["baseName", base_names,
                        "Select the name of the base that you want to use to create the plane "
                        "base from. This will reslice that base to make the desired plane"]]
        params = mlr.ui.params_dialog("Choose base to make plane from", params_info)
        if params is None:
            return None
        base_name = params["baseName"]
    else:
        base_name = base_names[0]
    canonical = view_get(v, "base", view_get(v, "baseNum", base_name))
    b = make_plane_base(canonical)
    _, ok = view_set_tf(v, "newBase", b)
    mlr.refresh_display(v.view_num)
    return view_get(v, "base") if ok else None


def _msize3(a) -> tuple:
    """MATLAB ``size`` of a volume, with a third dimension of 1 for a 2-D one."""
    shape = tuple(int(s) for s in np.shape(a))
    return (shape + (1, 1, 1))[:3] if len(shape) < 3 else shape[:3]


def make_plane_base(canonical) -> MatStruct:
    """mlrAnatomyMakePlaneBase after its dialog (mlrAnatomyPlugin.m:553-577): the plane base
    made from the volume base ``canonical`` at the default placement (centred, no rotation,
    canonicalDims(2) x canonicalDims(1) vertices): the canonical's fields, ``plane.canonical`` =
    its data (the same array), a coordMap of empty file names with ``anatFileName`` the
    canonical's name, type 2, name '<canonical>Plane'."""
    # copy info into to create this new base
    b = canonical.copy(deep=False)
    data = canonical.data
    plane = MatStruct(canonical=data)
    canonical_dims = _msize3(data)
    old = canonical.get("coordMap")
    cm = old.copy(deep=False) if isinstance(old, MatStruct) else MatStruct()
    cm.dims = np.array([canonical_dims], dtype=float)
    cm.innerSurfaceFileName = ""
    cm.innerCoordsFileName = ""
    cm.outerSurfaceFileName = ""
    cm.outerCoordsFileName = ""
    cm.curvFileName = ""
    cm.anatFileName = canonical.name
    cm.path = ""
    b.coordMap = cm
    b.type = 2.0
    # default position and rotation
    plane.x = 0.0
    plane.y = 0.0
    plane.z = 0.0
    plane.zRot = 0.0
    plane.yRot = 0.0
    plane.xRot = 0.0
    plane.width = float(canonical_dims[1])
    plane.height = float(canonical_dims[0])
    b.plane = plane
    # the coordinates and the resliced data
    b = calc_plane_coords(b)
    b.name = f"{canonical.name}Plane"
    return b


def calc_plane_coords(b) -> MatStruct:
    """calcPlaneCoords (mlrAnatomyPlugin.m:586-659): the plane base's vertices, triangles and data
    for its ``plane`` placement. The vertices are a plane.width x plane.height grid through the
    middle slice of the canonical volume (array coordinates; the first column runs over the
    volume's first dimension), rotated about the volume's centre -- rotxy*rotyz*rotxz for zRot,
    xRot, yRot in degrees -- and shifted by (x, y, z); innerCoords, outerCoords, coords (1 x n x
    1 x 3), innerVtcs and outerVtcs all hold them (one array: a plane has no thickness). The
    triangles connect the grid of canonicalDims(1) x canonicalDims(2) vertices. The data is the
    canonical resliced there: interp3 'linear' with 0 outside (render/imgproc.py interp3, MATLAB's
    interpolation), 1 x n. Returns a new base struct (``b`` is not changed)."""
    from ..render.imgproc import interp3
    b = b.copy(deep=False)
    plane = b.plane
    canonical = np.asarray(plane.canonical)
    canonical_dims = _msize3(canonical)
    d1, d2, d3 = (float(x) for x in canonical_dims)
    if canonical.ndim < 3:
        canonical = canonical.reshape(canonical_dims)      # (a view: no copy)

    # rotation matrix
    c = np.cos(np.pi * _num(plane.zRot) / 180)
    s = np.sin(np.pi * _num(plane.zRot) / 180)
    rotxy = np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)
    c = np.cos(np.pi * _num(plane.xRot) / 180)
    s = np.sin(np.pi * _num(plane.xRot) / 180)
    rotyz = np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]], dtype=float)
    c = np.cos(np.pi * _num(plane.yRot) / 180)
    s = np.sin(np.pi * _num(plane.yRot) / 180)
    rotxz = np.array([[c, 0, -s, 0], [0, 1, 0, 0], [s, 0, c, 0], [0, 0, 0, 1]], dtype=float)
    r = rotxy @ rotyz @ rotxz

    # the surface positions: [x y] = meshgrid(1:width,1:height), transposed, so that x runs
    # fastest in coords = [y(:) x(:) z(:)] (y and x swapped because of image coordinates)
    width, height = int(_num(plane.width)), int(_num(plane.height))
    x = np.tile(np.arange(1, width + 1, dtype=float), height)
    y = np.repeat(np.arange(1, height + 1, dtype=float), width)
    z = np.full(width * height, float(mround(d3 / 2)))
    coords = np.column_stack([y, x, z])
    # homogeneous, rotated about the volume's centre
    coords[:, 0] = coords[:, 0] - d1 / 2
    coords[:, 1] = coords[:, 1] - d2 / 2
    coords[:, 2] = coords[:, 2] - d3 / 2
    coords = np.column_stack([coords, np.ones(coords.shape[0])])
    coords = (r @ coords.T)[:3].T
    coords[:, 0] = coords[:, 0] + d1 / 2
    coords[:, 1] = coords[:, 1] + d2 / 2
    coords[:, 2] = coords[:, 2] + d3 / 2
    # the user's centre
    coords[:, 0] = coords[:, 0] + _num(plane.x)
    coords[:, 1] = coords[:, 1] + _num(plane.y)
    coords[:, 2] = coords[:, 2] + _num(plane.z)
    coords = np.ascontiguousarray(coords)

    cm = b.coordMap.copy(deep=False)
    n = coords.shape[0]
    cm.coords = coords.reshape(1, n, 1, 3)
    cm.outerCoords = cm.coords
    cm.innerCoords = cm.coords
    cm.innerVtcs = coords
    cm.outerVtcs = coords

    # the triangles: the upper/left and the bottom/right corners of the grid (MATLAB names the
    # volume's first dimension 'width' here and its second 'height')
    w, h = canonical_dims[0], canonical_dims[1]
    i, j = np.meshgrid(np.arange(1, w, dtype=float), np.arange(1, h, dtype=float), indexing="ij")
    cols = []
    for a_part, b_part in (((j, i - 1), (j + 1, i - 1)),          # 1a, 1b
                           ((j + 1, i - 1), (j, i)),              # 2a, 2b
                           ((j, i), (j + 1, i))):                 # 3a, 3b
        cols.append(np.concatenate([(a_part[0] + a_part[1] * h).ravel(order="F"),
                                    (b_part[0] + b_part[1] * h).ravel(order="F")]))
    cm.tris = np.column_stack(cols) if cols[0].size else np.zeros((0, 3))
    b.coordMap = cm

    # the data at the points
    data = interp3(canonical, coords[:, 1], coords[:, 0], coords[:, 2], "linear", 0)
    b.data = np.asarray(data).reshape(1, -1)
    return b


# ----------------------------------------------------------------------------------------------
# registrations
# ----------------------------------------------------------------------------------------------
def _plane_made(base):
    return None if base is None else f"Made plane base: {base.name}"


def _rois_imported(names):
    if not names:
        return None
    return f"Imported ROI{'' if len(names) == 1 else 's'}: {', '.join(names)}"


def register():
    """The plugin's registrations, made when the module is imported (MATLAB's install adds the
    two menu items with mlrAdjustGUI 'add','menu'): File > Base anatomy > Make plane after
    Import surface, with a separator, and File > ROI > Import Freesurfer Label after Import --
    named by their callbacks (mlrAdjustGUI names an item by its label: these have no tag) --, and
    the view install (:func:`install`). Registering again replaces them in place (tests call this
    after the registry was restored)."""
    register_command(MenuCommand(
        name="mlrAnatomyMakePlaneBase", label="Make plane", menu="/File/Base anatomy",
        after="/File/Base anatomy/Import surface", separator=True, title="Make plane",
        run=f"{__name__}:mlr_anatomy_make_plane_base", done=_plane_made), replace=True)
    register_command(MenuCommand(
        name="mlrAnatomyImportFreesurferLabel", label="Import Freesurfer Label",
        menu="/File/ROI", after="/File/ROI/Import", title="Import Freesurfer Label",
        run="mrpytools.roi.fslabel:import_freesurfer_label_command", done=_rois_imported),
        replace=True)
    register_view_install(f"{__name__}:install", name="mlrAnatomy")


register()
