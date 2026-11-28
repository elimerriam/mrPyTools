"""Tests for core/panels.py: the Qt-free model of mlrAdjustGUI's panels and controls (mlrAdjustGUI
'add','panel' / 'add','control' / 'get' / 'set', mlrGuiSet 'addPanel' / 'dispPanel' /
'hidePanel'), the listeners and user edits the GUI uses, MLR.panels in mrLastView.mat
(mrSaveView's viewSettings.panels, mrOpenWindow's restore), and the plugins' view installs that
mr_open_window runs before the restore."""

import os

import numpy as np
import pytest

from _session_factory import make_session
from mrpytools.core import panels as P
from mrpytools.core.lastview import mr_open_window, mr_save_view, restore_last_view
from mrpytools.core.mlr import close_session, mlr, open_session
from mrpytools.core.view import delete_view, new_view, view_get
from mrpytools.io import matfile
from mrpytools.io.matfile import MatStruct
from mrpytools.plugins import registry as R


@pytest.fixture
def view(tmp_path):
    v = make_session(str(tmp_path / "s"), [np.zeros((4, 4, 3, 5), np.float32)])
    yield v
    close_session()


@pytest.fixture
def events():
    """The events a global listener gets (removed afterwards)."""
    got = []
    P.add_listener(got.append)
    yield got
    P.remove_listener(got.append)


def _panel(v, name="My panel", size=.5):
    return P.adjust_gui(v, "add", "panel", name, size)


# ----------------------------------------------------------------------------------------------
# controls and their properties
# ----------------------------------------------------------------------------------------------
def test_property_names_values_and_defaults(view):
    p = _panel(view)
    s = P.adjust_gui(view, "add", "control", "sl", "panel", "My panel", "style", "slider",
                     "position", [0.1, 0.2, 0.3, 0.4], "Callback", print)
    assert isinstance(s, P.Control) and s.tag == "sl" and s.panel is p
    # MATLAB's defaults
    assert (s.get("Min"), s.get("Max"), s.get("SliderStep"), s.get("Value")) == \
        (0.0, 1.0, (0.01, 0.1), 0.0)
    assert s.get("Visible") == "on" and s.get("Enable") == "on" and s.get("String") == ""
    assert s.get("HorizontalAlignment") == "center" and s.get("Units") == "normalized"
    assert s.get("Position") == (0.1, 0.2, 0.3, 0.4) and s.get("Callback") is print
    # names case-insensitive and abbreviated as MATLAB allows
    assert s.get("value") == s.get("VALUE") == s.get("val") == 0.0
    assert s.get("pos") == s.get("position") and s.get("tooltip") == ""
    with pytest.raises(ValueError, match="no Foo property"):
        s.get("Foo")
    with pytest.raises(ValueError, match="Ambiguous"):
        s.get("s")                                   # Style, String, SliderStep
    # values as MATLAB keeps them
    s.set("Visible", False)
    assert s.get("Visible") == "off"
    s.set("visible", "ON")
    assert s.get("Visible") == "on"
    s.set("Value", np.array([[0.25]]))
    assert s.get("Value") == 0.25 and isinstance(s.get("Value"), float)
    s.set("Value", True)
    assert s.get("Value") == 1.0
    s.set("Value", [])
    assert s.get("Value") is None                   # MATLAB's []
    s.set("SliderStep", np.array([1.0, 15.0]) / 360)
    assert s.get("SliderStep") == (1 / 360, 15 / 360)
    for bad in (("Visible", "maybe"), ("Style", "knob"), ("Position", [1, 2]),
                ("Min", [1, 2]), ("Callback", "not callable"), ("HorizontalAlignment", "up")):
        with pytest.raises(ValueError):
            s.set(*bad)


def test_styles_strings_and_popup_defaults(view):
    _panel(view)
    pop = P.adjust_gui(view, "add", "control", "pop", "panel", "My panel", "style", "popup",
                       "String", ["a", "b"])
    radio = P.adjust_gui(view, "add", "control", "r", "panel", "My panel", "style", "radio")
    txt = P.adjust_gui(view, "add", "control", "t", "panel", "My panel", "style", "text",
                       "HorizontalAlignment", "Center", "String", "Alpha")
    lst = P.adjust_gui(view, "add", "control", "l", "panel", "My panel", "style", "list",
                       "String", np.array(["x", "y"], dtype=object), "Value", 2)
    assert pop.get("Style") == "popupmenu" and radio.get("Style") == "radiobutton"
    assert lst.get("Style") == "listbox" and lst.get("Value") == 2.0
    # a popup menu given no Value starts on its first item; other controls on 0
    assert pop.get("Value") == 1.0 and radio.get("Value") == 0.0
    assert txt.get("HorizontalAlignment") == "center"
    assert lst.get("String") == ["x", "y"]
    # a number given as String is the text MATLAB's uicontrol shows ('%g', measured by
    # validation/anatomy_check.m section E: not num2str's '0.33333'); get returns a copy of a list
    txt.set("String", 0.37)
    assert txt.get("String") == "0.37"
    txt.set("String", 1.0)
    assert txt.get("String") == "1"
    txt.set("String", 1 / 3)
    assert txt.get("String") == "0.333333"
    txt.set("String", 123456.789)
    assert txt.get("String") == "123457"
    txt.set("String", np.array([[1e-5]]))
    assert txt.get("String") == "1e-05"
    names = pop.get("String")
    names.append("c")
    assert pop.get("String") == ["a", "b"]
    assert sorted(pop.properties()) == sorted(P.PROPERTIES)


def test_matlab_text_conversions():
    assert P.matlab_num2str(1) == "1" and P.matlab_num2str(-3.0) == "-3"
    assert P.matlab_num2str(np.pi) == "3.1416" and P.matlab_num2str(123.456) == "123.456"
    assert P.matlab_num2str(0.46) == "0.46" and P.matlab_num2str(1e-7) == "1e-07"
    assert P.matlab_num2str(np.nan) == "NaN" and P.matlab_num2str(-np.inf) == "-Inf"
    assert P.matlab_num2str([1, 2]) == "1  2"
    # num2str keeps at most 16 significant digits (MATLAB R2025b, anatomy_check section E)
    assert P.matlab_num2str(1e15 / 3) == "333333333333333.3"
    assert P.matlab_num2str(np.pi * 1e10) == "31415926535.8979"
    # a uicontrol's String set to a number: MATLAB's '%g' (six significant digits)
    assert P.uicontrol_number_text(1 / 3) == "0.333333" and P.uicontrol_number_text(-2) == "-2"
    assert P.uicontrol_number_text(np.nan) == "NaN" and P.uicontrol_number_text(np.inf) == "Inf"
    # sprintf('%i', x): MATLAB prints a value that is not an integer with %e
    assert P.sprintf_i(30.0) == "30" and P.sprintf_i(12.5) == "1.250000e+01"
    assert P.sprintf_i(-0.25) == "-2.500000e-01" and P.sprintf_i(np.array([[7.0]])) == "7"
    assert P.sprintf_i(np.nan) == "NaN" and P.sprintf_i(np.inf) == "Inf"
    # they are mlab's (MATLAB-behaviour helpers live there), still importable from here
    from mrpytools import mlab
    from mrpytools.combine import mexpr
    assert P.matlab_num2str is mlab.num2str is mexpr.num2str
    assert P.sprintf_i is mlab.sprintf_i and P._g is mlab.sprintf_g


# ----------------------------------------------------------------------------------------------
# mlrAdjustGUI
# ----------------------------------------------------------------------------------------------
def test_adjust_gui_panels(view, headless_ui):
    p = _panel(view, "Multiple base display", .5)
    assert isinstance(p, P.Panel) and p.size == 0.5 and p.visible and p.view_num == 1
    assert mlr.panels == [p] and P.view_panels(view) == [p] and P.view_panels(1) == [p]
    assert P.find_panel(view, "Multiple base display") is p
    # MLR.panels{i} = {name, handle, percentSize, visible}; viewGet 'panelHandle'
    assert (p[0], p[1], p[2], p[3]) == ("Multiple base display", p, 0.5, True) and len(p) == 4
    assert view_get(view, "panelHandle", "Multiple base display") is p
    # MATLAB quirk: with the name alone the panel is called 'Default panel', size 0.25
    q = P.adjust_gui(view, "add", "panel", "Named")
    assert q.name == "Default panel" and q.size == 0.25
    assert P.adjust_gui(view, "add", "panel", "Bad", 2) is None
    assert P.adjust_gui(view, "add", "panel", "Bad", "big") is None
    assert headless_ui.messages[-1] == "(mlrAdjustGUI) Panel must specify a percent size " \
        "between 0 and 1"
    # adding a panel the view has returns it
    assert P.adjust_gui(view, "add", "panel", "Multiple base display", .3) is p and p.size == .5
    # the mlrGuiSet calls go to the mlr.gui_set hook too
    sets = [c.args for c in headless_ui.calls_to("gui_set")]
    assert ("addPanel", "Multiple base display", 0.5) in sets
    assert ("dispPanel", "Multiple base display") in sets


def test_adjust_gui_controls(view, headless_ui):
    _panel(view)
    c = P.adjust_gui(view, "add", "control", "edit1", "panel", "My panel", "style", "edit")
    assert P.adjust_gui(view, "get", "edit1") is c and P.find_control(view, "edit1") is c
    assert P.adjust_gui(view, "get", "nothing") is None
    assert P.adjust_gui(view, "list") == {"edit1": c}
    # MATLAB's messages
    assert P.adjust_gui(view, "add", "control", "edit1", "panel", "My panel") is None
    assert headless_ui.messages[-1] == "(mlrAdjustGUI:addControl) Already added menu item: edit1"
    assert P.adjust_gui(view, "add", "control", "x", "panel", "No such panel") is None
    assert headless_ui.messages[-1] == "(mlrAdjustGUI) Could not find panel: No such panel"
    assert P.adjust_gui(view, "add", "control", "y", "panel") is None
    assert "matching property value" in headless_ui.messages[-1]
    assert P.adjust_gui(view, "add", "control", "z", "style", "edit") is None
    assert P.find_control(view, "z") is None
    # 'set'
    P.adjust_gui(view, "set", "edit1", "String", "12")
    assert c.get("String") == "12"
    P.adjust_gui(view, "set", "nothing", "Visible", "off")
    assert headless_ui.messages[-1] == "(mlrAdjustGUI:setItemProperty) Could not find control: " \
        "nothing"
    P.adjust_gui(view, "set", "edit1", "Colour", "red")
    assert "Could not find property Colour of uicontrol edit1" in headless_ui.messages[-1]
    P.adjust_gui(view, "set", "edit1", "Visible", "perhaps")
    assert "is invalid for uicontrol edit1 property visible" in headless_ui.messages[-1]
    assert c.get("Visible") == "on"
    P.adjust_gui(view, "set", "edit1", "Visible")
    assert "Requires 3 arguments" in headless_ui.messages[-1]
    # the panel's View menu item (mrOpenWindow unchecks it after hidePanel): the window's
    n = len(headless_ui.messages)
    P.adjust_gui(view, "set", "My panel", "Checked", "off")
    assert len(headless_ui.messages) == n
    # menus, interrogators and colormaps are registrations
    for what in ("menu", "interrogator", "colormap"):
        with pytest.raises(NotImplementedError, match="registrations"):
            P.adjust_gui(view, "add", what, "x", "/Plots")
    P.adjust_gui(view, "frobnicate")
    assert headless_ui.messages[-1] == "(mlrAdjustGUI) Unknown command: frobnicate"
    assert P.adjust_gui(None, "get", "edit1") is None
    assert headless_ui.messages[-1] == "(mlrAdjustGUI) Empty view. Is MLR closed?"


def test_panels_belong_to_their_view(view):
    p1 = _panel(view, "Shared")
    c1 = P.adjust_gui(view, "add", "control", "c", "panel", "Shared", "style", "edit")
    w = new_view()
    p2 = _panel(w, "Shared")
    c2 = P.adjust_gui(w, "add", "control", "c", "panel", "Shared", "style", "edit")
    assert p2 is not p1 and mlr.panels == [p1, p2]
    assert P.view_panels(view) == [p1] and P.view_panels(w) == [p2]
    assert P.adjust_gui(view, "get", "c") is c1 and P.adjust_gui(w, "get", "c") is c2
    assert c1.view is view and c2.view is w
    delete_view(w)
    assert c2.view is None


def test_panels_are_removed_with_their_view_and_the_session(view, tmp_path, events, caplog):
    """delete_view takes the view's panels out of mlr.panels, close_session (also open_session's)
    all of them: each with PanelEvent('removed', panel, None, None, None) to the panel's own
    listeners and the global ones, the view still there during the event; a listener that fails
    is logged and the others still get it; then no event comes for that panel any more."""
    a = _panel(view, "A", .4)
    ca = P.adjust_gui(view, "add", "control", "ca", "panel", "A", "style", "edit")
    w = new_view()
    b = _panel(w, "B", .3)
    cb = P.adjust_gui(w, "add", "control", "cb", "panel", "B", "style", "checkbox")
    own_a, own_b, own_cb, seen_views = [], [], [], []
    a.add_listener(own_a.append)
    b.add_listener(own_b.append)
    b.add_listener(lambda e: seen_views.append(e.panel.view))
    cb.add_listener(own_cb.append)
    events.clear()
    delete_view(w)
    removed_b = P.PanelEvent("removed", b, None, None, None)
    assert mlr.panels == [a] and P.view_panels(w) == []
    assert events == [removed_b] and own_b == [removed_b] and own_a == [] and own_cb == []
    assert seen_views == [w] and b.view is None          # the view was there during the event
    # the removed panel is still readable, and silent
    assert b.name == "B" and b.controls["cb"] is cb and cb.get("Style") == "checkbox"
    cb.set("Value", 1)
    assert cb.get("Value") == 1.0 and events == [removed_b] and own_b == [removed_b]
    assert own_cb == [] and b._listeners == [] and cb._listeners == []
    # a listener that fails: logged, the others still get the event
    def broken(e):
        raise RuntimeError("the dock is gone")
    a.add_listener(broken)
    with caplog.at_level("ERROR", logger="mrpytools.panels"):
        close_session()
    removed_a = P.PanelEvent("removed", a)
    assert events[-1] == removed_a and own_a == [removed_a] and mlr.panels is None
    assert "the dock is gone" in caplog.text and "panel 'A'" in caplog.text
    assert ca.view is None
    # open_session closes the session it replaces, panels and all
    open_session(str(tmp_path / "s"))
    v = new_view()
    c = _panel(v, "C")
    events.clear()
    open_session(str(tmp_path / "s"))
    assert events == [P.PanelEvent("removed", c)] and mlr.panels is None
    # nothing to remove: no event
    assert P.remove_panels() == [] and P.remove_panels(1) == [] and events[-1].panel is c
    # remove_panels by view number, as delete_view calls it
    v = new_view()
    d, e = _panel(v, "D"), _panel(v, "E", .2)
    assert P.remove_panels(v.view_num) == [d, e] and events[-2:] == [
        P.PanelEvent("removed", d), P.PanelEvent("removed", e)]


def test_entries_in_matlabs_form_do_not_stop_the_removal(view, events):
    """A script may put MATLAB's {name, handle, percentSize, visible} entries into mlr.panels
    (viewGet 'panelHandle' reads them): delete_view and close_session leave them alone."""
    a = _panel(view, "A")
    w = new_view()
    mlr.panels.append(("MATLAB panel", None, 0.2, True))
    assert P.view_panels(view) == [a] and P.view_panels(w) == []
    delete_view(w)
    assert mlr.panels == [a, ("MATLAB panel", None, 0.2, True)]
    events.clear()
    close_session()
    assert events == [P.PanelEvent("removed", a)] and mlr.panels is None


# ----------------------------------------------------------------------------------------------
# shown and hidden
# ----------------------------------------------------------------------------------------------
def test_disp_and_hide_panel(view, headless_ui, events):
    a = _panel(view, "A", .6)
    b = _panel(view, "B", .5)
    # B does not fit below A (0.6 + 0.5 > 1): MATLAB's message, B stays hidden
    assert a.visible and not b.visible
    assert headless_ui.messages[-1] == "(mlrGuiSet) Could not display panel B, because there " \
        "is not enough space"
    P.hide_panel(view, "A")
    assert not a.visible
    P.disp_panel(view, "B")
    assert b.visible
    P.disp_panel(view, "A")          # MATLAB checks only the panels before A in the list
    assert a.visible
    P.hide_panel(view, "nothing")    # (mlrGuiSet runs all the same)
    assert [(e.kind, e.panel.name) for e in events if e.kind in ("panel", "visible")] == [
        ("panel", "A"), ("visible", "A"), ("panel", "B"), ("visible", "A"), ("visible", "B"),
        ("visible", "A")]
    sets = [c.args for c in headless_ui.calls_to("gui_set")]
    assert ("hidePanel", "A") in sets and ("hidePanel", "nothing") in sets


# ----------------------------------------------------------------------------------------------
# listeners and user edits
# ----------------------------------------------------------------------------------------------
def test_listeners(view, events):
    p = _panel(view)
    panel_events, control_events = [], []
    p.add_listener(panel_events.append)
    c = P.adjust_gui(view, "add", "control", "chk", "panel", "My panel", "style", "checkbox",
                     "String", "MultiDisplay")
    c.add_listener(control_events.append)
    c.set("Value", 1)
    c.set("Value", 1)                       # no change: no event
    c.set("String", "Contours")
    kinds = [(e.kind, e.prop, e.value) for e in events]
    assert kinds[:2] == [("panel", None, None), ("visible", None, None)]
    assert kinds[2:] == [("control", None, None), ("property", "Value", 1.0),
                         ("property", "String", "Contours")]
    assert events[2].control is c and events[2].panel is p
    assert [e.kind for e in panel_events] == ["control", "property", "property"]
    assert [(e.prop, e.value) for e in control_events] == [("Value", 1.0), ("String", "Contours")]
    c.remove_listener(control_events.append)
    p.remove_listener(panel_events.append)
    c.set("Value", 0)
    assert len(control_events) == 2 and len(panel_events) == 3 and events[-1].value == 0.0


def test_user_edits(view, headless_ui):
    _panel(view)
    calls = []

    def cb(v, control, *extra):
        calls.append((v, control.tag, control.get("Value"), control.get("String"), extra))

    def add(tag, *props):
        return P.adjust_gui(view, "add", "control", tag, "panel", "My panel", *props)
    pop = add("pop", "style", "popupmenu", "String", ["a", "b", "c"], "Callback", cb)
    sl = add("sl", "style", "slider", "Min", -100, "Max", 100, "Callback", cb)
    ed = add("ed", "style", "edit", "Callback", (cb, "extra", 2))
    chk = add("chk", "style", "checkbox", "Callback", (cb, "base"))
    rad = add("rad", "style", "radio", "Callback", cb)
    txt = add("txt", "style", "text", "Callback", cb)
    btn = add("btn", "style", "pushbutton", "Callback", cb)
    assert P.user_edit(pop, 3) and pop.get("Value") == 3.0
    assert P.user_edit(sl, 250) and sl.get("Value") == 100.0         # clipped to [Min, Max]
    assert P.user_edit(sl, -12.5) and sl.get("Value") == -12.5
    assert P.user_edit(ed, "0.5") and ed.get("String") == "0.5"
    assert P.user_edit(chk) and chk.get("Value") == 1.0              # a click toggles
    assert P.user_edit(chk) and chk.get("Value") == 0.0
    assert P.user_edit(chk, True) and chk.get("Value") == 1.0
    assert P.user_edit(rad) and rad.get("Value") == 1.0              # (radio buttons toggle too)
    assert P.user_edit(btn)
    assert not P.user_edit(txt)                                      # text takes no edit
    assert [c[1:] for c in calls] == [
        ("pop", 3.0, ["a", "b", "c"], ()), ("sl", 100.0, "", ()), ("sl", -12.5, "", ()),
        ("ed", 0.0, "0.5", ("extra", 2)), ("chk", 1.0, "", ("base",)),
        ("chk", 0.0, "", ("base",)), ("chk", 1.0, "", ("base",)), ("rad", 1.0, "", ()),
        ("btn", 0.0, "", ())]
    assert all(c[0] is view for c in calls)
    # hidden or disabled controls take no edit
    n = len(calls)
    pop.set("Visible", "off")
    assert not P.user_edit(pop, 1) and pop.get("Value") == 3.0
    ed.set("Enable", "inactive")
    assert not P.user_edit(ed, "1") and ed.get("String") == "0.5"
    assert len(calls) == n
    # a callback's error is reported (MATLAB: 'Error while evaluating UIControl Callback')
    sl.set("Callback", lambda v, c: 1 / 0)
    assert not P.user_edit(sl, 1)
    assert len(headless_ui.errors) == 1 and "ZeroDivisionError" in headless_ui.errors[0].text
    headless_ui.errors.clear()
    with pytest.raises(ZeroDivisionError):
        P.run_callback(sl, report=False)
    # no callback: nothing runs
    btn.set("Callback", None)
    assert not P.user_edit(btn)


# ----------------------------------------------------------------------------------------------
# mrLastView.mat
# ----------------------------------------------------------------------------------------------
def test_panels_cells_are_matlabs(view, tmp_path):
    assert P.panels_cells(view) is None and P.panels_cells() is None
    _panel(view, "A", .5)
    _panel(view, "B", .25)
    P.hide_panel(view, "B")
    cells = P.panels_cells(view)
    assert cells.shape == (1, 2) and cells.dtype == object
    assert [list(c.ravel()) for c in cells.ravel()] == [["A", None, 0.5, True],
                                                       ["B", None, 0.25, False]]
    # written as MATLAB writes MLR.panels: a cell of {name, [], percentSize, visible}
    path = str(tmp_path / "vs.mat")
    matfile.savemat(path, {"viewSettings": MatStruct(panels=cells, version=2.0)},
                    compress=False)
    back = matfile.loadmat(path)["viewSettings"].panels
    assert back.shape == (1, 2)
    b = back[0, 1]
    assert b.shape == (1, 4) and b[0, 0] == "B" and float(np.ravel(b[0, 2])[0]) == 0.25
    assert matfile.is_empty(b[0, 1]) and np.asarray(b[0, 3]).dtype == bool and not b[0, 3]


def test_restore_hides_the_panels_saved_hidden(view, headless_ui):
    _panel(view, "Kept")
    _panel(view, "Hidden", .25)
    lv = view.to_matlab()
    settings = MatStruct(panels=P.panels_cells(view), version=2.0)
    P.hide_panel(view, "Hidden")
    settings_hidden = MatStruct(panels=P.panels_cells(view), version=2.0)
    w = new_view()
    _panel(w, "Kept")
    _panel(w, "Hidden", .25)
    restore_last_view(w, lv, settings)
    assert [p.visible for p in P.view_panels(w)] == [True, True]
    restore_last_view(w, lv, settings_hidden)
    assert [p.visible for p in P.view_panels(w)] == [True, False]


def test_save_and_reopen_with_a_plugin_panel(tmp_path, headless_ui):
    """The plugin's view install runs in mr_open_window with a window, before mrLastView.mat is
    restored; the panel the user hid comes back hidden. Without a window nothing is installed."""
    seen = []

    def install(v):
        seen.append(("install", len(view_get(v, "baseNames") or [])))
        P.adjust_gui(v, "add", "panel", "Plugin panel", .4)
        P.adjust_gui(v, "add", "control", "box", "panel", "Plugin panel", "style", "edit")
    R.register_view_install(install, name="testPanelPlugin")
    root = str(tmp_path / "s")
    make_session(root, [np.zeros((4, 4, 3, 5), np.float32)])
    try:
        v = mr_open_window(figure=object())
        assert seen == [("install", 0)] and P.find_control(v, "box") is not None
        P.hide_panel(v, "Plugin panel")
        assert mr_save_view(v) == os.path.join(root, "mrLastView.mat")
        vs = matfile.loadmat(os.path.join(root, "mrLastView.mat"))["viewSettings"]
        assert list(vs.panels[0, 0].ravel())[0] == "Plugin panel" and not vs.panels[0, 0][0, 3]
        close_session()
        open_session(root)
        v = mr_open_window(figure=object())
        assert seen[-1] == ("install", 0)            # before the restore
        (p,) = P.view_panels(v)
        assert p.name == "Plugin panel" and not p.visible
        close_session()
        open_session(root)
        v = mr_open_window()                         # no window: no install
        assert len(seen) == 2 and P.view_panels(v) == []
    finally:
        close_session()
