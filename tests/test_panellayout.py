"""Tests for gui/panellayout.py (no Qt): where the plugins' panels and their controls go in the main
window (MATLAB's mlrGuiSet dispPanel / hidePanel and normalized uicontrol positions), what a
control's widget shows and when an edit box edits, and the mapping of MATLAB's continuous slider
Value onto a QSlider's integer positions."""

import logging
import math

import pytest

from mrpytools.gui import panellayout as PL


# ----------------------------------------------------------------------------------------------
# the column
# ----------------------------------------------------------------------------------------------
def test_column_width_is_a_quarter_of_the_window():
    # (the preferred and largest width: the window's layout may give the column less, down to
    # COLUMN_MIN_WIDTH, before the window gets wider)
    assert PL.column_width(1180) == 295                  # MATLAB: x 0.75, width 0.25
    assert PL.column_width(2000) == 500
    assert PL.column_width(600) == PL.COLUMN_MIN_WIDTH == 200     # a narrow window
    assert PL.column_width(0) == 200 and PL.column_width(-5) == 200
    assert PL.column_width(1000, minimum=0) == 250
    assert PL.right_margin(1180) == 12 and PL.right_margin(1000) == 10    # marginSize 0.01
    assert PL.MARGIN == 0.01 and PL.COLUMN_FRACTION == 0.25


# ----------------------------------------------------------------------------------------------
# controls in a panel
# ----------------------------------------------------------------------------------------------
def test_control_rect_from_matlabs_normalized_position():
    # mlrAnatomy's popup [0.01 0.92 0.98 0.07] in a panel whose inner area is 280 x 390 pixels:
    # edges at 0.01*280 = 2.8 -> 3, 0.99*280 = 277.2 -> 277; y from the bottom: the top edge at
    # (1 - 0.99)*390 = 3.9 -> 4, the bottom edge at (1 - 0.92)*390 = 31.2 -> 31
    assert PL.control_rect((0.01, 0.92, 0.98, 0.07), 280, 390) == (3, 4, 274, 27)
    # the Alpha row: text, slider, edit box (MATLAB leaves 0.01 between them)
    text = PL.control_rect((0.01, 0.76, 0.2, 0.07), 280, 390)
    slider = PL.control_rect((0.22, 0.76, 0.57, 0.07), 280, 390)
    edit = PL.control_rect((0.8, 0.76, 0.19, 0.07), 280, 390)
    assert text[1] == slider[1] == edit[1] and text[3] == slider[3] == edit[3]
    assert text[0] + text[2] < slider[0] and slider[0] + slider[2] < edit[0]
    assert edit[0] + edit[2] == 277                       # (0.99 of the width)
    # the rows stack downwards: a higher y is nearer the top
    rows = [PL.control_rect((0.01, y, 0.98, 0.07), 280, 390)[1] for y in (0.92, 0.84, 0.76)]
    assert rows == sorted(rows) and rows[0] < rows[1] < rows[2]


@pytest.mark.parametrize("w,h", [(280, 390), (201, 333), (517, 401), (3, 7)])
def test_controls_that_touch_in_normalized_units_touch_on_screen(w, h):
    left = PL.control_rect((0.0, 0.0, 0.33, 0.5), w, h)
    right = PL.control_rect((0.33, 0.0, 0.67, 0.5), w, h)
    top = PL.control_rect((0.0, 0.5, 1.0, 0.5), w, h)
    assert left[0] == 0 and left[0] + left[2] == right[0] and right[0] + right[2] == w
    assert top[1] == 0 and top[1] + top[3] == left[1] and left[1] + left[3] == h
    whole = PL.control_rect((0, 0, 1, 1), w, h)
    assert whole == (0, 0, w, h)


def test_control_rect_in_pixels_and_degenerate_sizes():
    # 'pixels': from the panel's bottom left
    assert PL.control_rect((10, 20, 50, 30), 280, 390, units="pixels") == (10, 340, 50, 30)
    assert PL.control_rect((0, 0, 0, 0), 280, 390) == (0, 390, 0, 0)
    assert PL.control_rect((0.5, 0.5, -0.1, -0.1), 100, 100)[2:] == (0, 0)     # never negative


def test_control_rect_warns_about_units_it_does_not_have(monkeypatch, caplog):
    """MATLAB's 'characters', 'points', 'inches' and 'centimeters' are placed as normalized --
    not silently: a warning in the log, once per unit (control_rect runs at every resize)."""
    monkeypatch.setattr(PL, "_WARNED_UNITS", set())
    with caplog.at_level(logging.WARNING, logger="mrpytools.gui"):
        for units in ("normalized", "pixels"):
            PL.control_rect((0.1, 0.1, 0.5, 0.5), 200, 100, units=units)
        assert caplog.records == []
        r = PL.control_rect((0.1, 0.1, 0.5, 0.5), 200, 100, units="points")
        assert r == PL.control_rect((0.1, 0.1, 0.5, 0.5), 200, 100)
        PL.control_rect((0.2, 0.1, 0.5, 0.5), 300, 100, units="points")
        PL.control_rect((0.2, 0.1, 0.5, 0.5), 300, 100, units="characters")
    messages = [rec.getMessage() for rec in caplog.records]
    assert len(messages) == 2 and all(rec.levelno == logging.WARNING for rec in caplog.records)
    assert "'points'" in messages[0] and "'characters'" in messages[1]
    assert "normalized" in messages[0]


# ----------------------------------------------------------------------------------------------
# what a control's widget shows; when an edit box edits
# ----------------------------------------------------------------------------------------------
def test_popup_and_listbox_items_and_selection():
    assert PL.control_items(["a", "b"]) == ["a", "b"]
    assert PL.control_items("a|b|c") == ["a", "b", "c"]          # MATLAB's 'a|b|c'
    assert PL.control_items("") == [] and PL.control_items(None) == []
    assert PL.control_items(("x", 3)) == ["x", "3"]
    # a popup's Value: the 1-based item; none for a Value beyond the list (a plugin sets the new
    # String before the Value), not whole, empty or several
    assert PL.popup_index(1.0, 3) == 0 and PL.popup_index(3, 3) == 2
    for bad in (0.0, 4.0, 1.5, float("nan"), float("inf"), None, (1.0, 2.0), "x"):
        assert PL.popup_index(bad, 3) == -1, bad
    assert PL.popup_index(1.0, 0) == -1
    # a listbox: one row or several; Max - Min > 1 selects several (MATLAB)
    assert PL.listbox_rows(2.0) == {1} and PL.listbox_rows((1.0, 3.0)) == {0, 2}
    assert PL.listbox_rows(None) == set() and PL.listbox_rows(0.0) == set()
    assert PL.listbox_rows((1.0, 2.5, float("nan"))) == {0}
    assert PL.listbox_value([3]) == 3 and PL.listbox_value([3, 1]) == (1, 3)
    assert PL.listbox_value([]) is None
    assert PL.listbox_multiple(0, 2) and not PL.listbox_multiple(0, 1)


def test_texts_numbers_and_checks():
    assert PL.control_text("Alpha") == "Alpha" and PL.control_text(None) == ""
    assert PL.control_text(["one", "two"]) == "one"               # an edit box, a button
    assert PL.control_text(["one", "two"], multiline=True) == "one\ntwo"     # a text control
    assert PL.control_text([]) == ""
    assert PL.value_number(0.5, 1.0) == 0.5 and PL.value_number(None, -100) == -100.0
    assert PL.value_number((1.0, 2.0), 3) == 3.0
    assert PL.is_checked(1.0, 1.0) and not PL.is_checked(0.0, 1.0)
    assert PL.is_checked(5.0, 5) and not PL.is_checked(None, 1.0)
    assert not PL.is_checked((1.0, 1.0), 1.0)


def test_edit_box_commits_on_return_or_after_a_change():
    """MATLAB runs an edit box's Callback on Return -- also with the text unchanged -- and when
    the box loses the focus after a change."""
    assert PL.edit_commits("0.5", "0.5", returned=True)
    assert PL.edit_commits("0.7", "0.5", returned=True)
    assert PL.edit_commits("0.7", "0.5", returned=False)
    assert not PL.edit_commits("0.5", "0.5", returned=False)
    assert not PL.edit_commits("a", ["a", "b"], returned=False)    # (a String list: its first)
    assert PL.edit_commits("", None, returned=True) and not PL.edit_commits("", None, False)


# ----------------------------------------------------------------------------------------------
# panels in the column (mlrGuiSet dispPanel / hidePanel)
# ----------------------------------------------------------------------------------------------
def test_panel_top_and_fit_are_dispPanels():
    panels = [(0.5, True), (0.3, False), (0.25, True), (0.5, False)]
    assert PL.panel_top(panels, 0) == 1.0
    assert PL.panel_top(panels, 1) == 0.5                 # only visible panels count
    assert PL.panel_top(panels, 2) == 0.5
    assert PL.panel_top(panels, 3) == 0.25
    assert PL.panel_fits(panels, 0) and PL.panel_fits(panels, 1) and PL.panel_fits(panels, 2)
    assert not PL.panel_fits(panels, 3)                    # 0.25 - 0.5 < 0: not shown
    assert PL.panel_fits([(1.0, False)], 0)


def test_panel_rect_is_matlabs_position_in_the_column():
    # mlrAnatomy's panel (size 0.5) at the top of a 300 x 800 column, right margin 12 pixels:
    # MATLAB's [.75, 1-.5-.01, .25-.01, (1-.02)*.5]: bottom 0.49, top edge 0.98 of the height
    assert PL.panel_rect(1.0, 0.5, 300, 800, 12) == (0, 16, 288, 392)
    # a second panel (size 0.25) under it: its top edge at panelY - margin - 2*margin*size =
    # 0.485, the first one's bottom at 0.49 -- 0.005 of the height between them
    x, y, w, h = PL.panel_rect(0.5, 0.25, 300, 800, 12)
    assert (x, w) == (0, 288) and y == 412 and y - (16 + 392) == 4
    assert h == round(0.98 * 0.25 * 800)
    # a panel of size 1: MATLAB's formula puts its bottom 0.01 below the figure's (clipped)
    assert PL.panel_rect(1.0, 1.0, 100, 100) == (0, 3, 100, 98)


class _P:
    """A panel stand-in: a key with a name."""

    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return self.name


def test_panel_stack_keeps_matlabs_places():
    """A panel goes under the visible panels added before it when it is shown, and stays there:
    hiding a panel above leaves its space empty (MATLAB's 'FIX, FIX, FIX'), and a panel shown
    while one above is hidden can land on another (MATLAB too)."""
    A, B, C = _P("A"), _P("B"), _P("C")
    st = PL.PanelStack()
    vis = {A: True, B: False, C: False}
    size = {A: 0.5, B: 0.5, C: 0.5}

    def rows(*keys):
        return [(k, size[k], vis[k]) for k in keys]

    assert st.show(A, rows(A, B)) == 1.0
    vis[B] = True
    assert st.show(B, rows(A, B)) == 0.5
    r = st.rects(rows(A, B), 300, 1000, 10)
    assert r[A] == PL.panel_rect(1.0, 0.5, 300, 1000, 10)
    assert r[B] == PL.panel_rect(0.5, 0.5, 300, 1000, 10)
    vis[A] = False                                        # hidePanel A: B does not move up
    assert st.rects(rows(A, B), 300, 1000, 10) == {B: r[B]}
    vis[A] = True                                         # dispPanel A: back at the top
    assert st.show(A, rows(A, B)) == 1.0
    vis[A] = False                                        # A hidden, then C added and shown:
    vis[C] = True                                         # under B, i.e. where B is
    assert st.show(C, rows(A, B, C)) == 0.5
    assert st.rects(rows(A, B, C), 300, 1000)[C] == st.rects(rows(A, B, C), 300, 1000)[B]
    # a panel that does not fit is not placed (core/panels.py does not show it)
    D = _P("D")
    size[D], vis[D] = 0.6, True
    assert st.show(D, rows(A, B, C, D)) is None and st.top(D) is None
    assert D not in st.rects(rows(A, B, C, D), 300, 1000)
    # forget; an unknown key
    st.forget(B)
    assert st.top(B) is None and st.show(_P("E"), rows(A, B)) is None


def test_panel_stack_places_panels_that_were_there_before_in_order():
    A, B = _P("A"), _P("B")
    st = PL.PanelStack()
    r = st.rects([(A, 0.25, True), (B, 0.5, True)], 200, 400)
    assert r == {A: PL.panel_rect(1.0, 0.25, 200, 400), B: PL.panel_rect(0.75, 0.5, 200, 400)}
    assert st.top(A) == 1.0 and st.top(B) == 0.75
    assert PL.PanelStack().rects([(A, 0.5, False)], 200, 400) == {}


# ----------------------------------------------------------------------------------------------
# sliders
# ----------------------------------------------------------------------------------------------
def test_slider_positions_fit_matlabs_steps():
    assert PL.slider_positions((0.1, 0.25)) == 1000                  # Alpha: lcm(10, 4) = 20
    assert PL.slider_positions((1 / 360, 15 / 360)) == 1080          # rotate: lcm(360, 24)
    assert PL.slider_positions((1 / 200, 10 / 200)) == 1000          # centre: lcm(200, 20)
    assert PL.slider_positions((0.01, 0.1)) == 1000                  # MATLAB's default
    assert PL.slider_positions((1 / 7, 2 / 7)) == 1001
    assert PL.slider_positions((0.3, 0.5)) == 1000
    # not simple fractions, zero or negative steps: the least number of positions
    assert PL.slider_positions((0.0123, 0.1)) == 1000
    assert PL.slider_positions((math.pi / 100, 0.1)) == 1000
    assert PL.slider_positions((0.0123456789, 0.1)) == 1620          # (1/81 to 1e-10)
    assert PL.slider_positions((0.0, 0.1)) == 1000 and PL.slider_positions((-0.1, 0.1)) == 1000
    assert PL.slider_positions((1 / 997, 1 / 991)) == 1000           # lcm beyond the maximum
    for step in ((0.1, 0.25), (1 / 360, 15 / 360), (1 / 200, 10 / 200), (1 / 7, 2 / 7)):
        n = PL.slider_positions(step)
        for s in step:
            assert abs(s * n - round(s * n)) < 1e-9, (step, n)        # whole positions


def test_alpha_slider_scale():
    sc = PL.SliderScale(0, 1, (0.1, 0.25))
    assert sc.positions == 1000 and sc.single_step() == 100 and sc.page_step() == 250
    assert sc.position(0.5) == 500 and sc.value(500) == 0.5
    assert sc.position(0.37) == 370 and sc.value(370) == 0.37
    assert sc.value(0) == 0.0 and sc.value(1000) == 1.0 and sc.value(2000) == 1.0
    assert sc.position(-1) == 0 and sc.position(7) == 1000 and sc.position(None) == 0
    # MATLAB's arrow and trough steps, from the Value, clipped to [Min, Max]
    assert sc.stepped(0.5, "minor+") == pytest.approx(0.6, abs=1e-15)
    assert sc.stepped(0.5, "minor-") == pytest.approx(0.4, abs=1e-15)
    assert sc.stepped(0.5, "major+") == 0.75 and sc.stepped(0.5, "major-") == 0.25
    assert sc.stepped(0.95, "minor+") == 1.0 and sc.stepped(0.1, "major-") == 0.0
    assert sc.stepped(None, "minor+") == pytest.approx(0.1)
    assert sc.stepped(0.3, "min") == 0.0 and sc.stepped(0.3, "max") == 1.0
    # an arrow click is exactly one single step of the thumb
    for v in (0.0, 0.2, 0.5):
        assert sc.position(sc.stepped(v, "minor+")) == sc.position(v) + sc.single_step()
    with pytest.raises(ValueError):
        sc.stepped(0.5, "sideways")


def test_rotate_and_centre_slider_scales():
    rot = PL.SliderScale(0, 360, (1 / 360, 15 / 360))
    assert rot.positions == 1080 and rot.single_step() == 3 and rot.page_step() == 45
    assert rot.value(3) == 1.0 and rot.value(45) == 15.0 and rot.value(1080) == 360.0
    assert rot.stepped(0, "minor+") == pytest.approx(1.0) and rot.stepped(0, "major+") == 15.0
    # the step starts from the Value (12.5, typed in the edit box), not from the nearest position
    # (round(37.5) = 38, i.e. 12.67): MATLAB's 13.5, which the plugin's callback rounds to 14
    assert rot.position(12.5) == 38 and rot.stepped(12.5, "minor+") == 13.5
    assert rot.stepped(359.5, "minor+") == 360.0 and rot.stepped(10, "major-") == 0.0
    cen = PL.SliderScale(-100, 100, (1 / 200, 10 / 200))
    assert cen.positions == 1000 and cen.single_step() == 5 and cen.page_step() == 50
    assert cen.position(0) == 500 and cen.value(500) == 0.0
    assert cen.value(0) == -100.0 and cen.value(1000) == 100.0 and cen.value(505) == 1.0
    assert cen.stepped(0, "minor+") == pytest.approx(1.0) and cen.stepped(0, "major-") == -10.0
    assert cen.stepped(-100, "minor-") == -100.0
    assert cen.span == 200.0


def test_slider_scale_without_a_range():
    sc = PL.SliderScale(1, 1, (0.01, 0.1))                 # MATLAB warns and does not draw it
    assert sc.span == 0.0 and sc.position(1) == 0 and sc.value(500) == 1.0
    assert sc.stepped(1, "minor+") == 1.0
    sc = PL.SliderScale(2, 1)                              # Max < Min
    assert sc.span == 0.0 and sc.position(1.5) == 0 and sc.value(10) == 2.0


def test_slider_scale_with_values_that_are_not_numbers():
    sc = PL.SliderScale(0, 1, (0.1, 0.25))
    nan = float("nan")
    assert sc.position(nan) == 0 and sc.position(float("inf")) == 1000
    assert sc.stepped(nan, "minor+") == pytest.approx(0.1)
    bad = PL.SliderScale(0, 1, (nan, -1.0))
    assert bad.positions == 1000 and bad.single_step() == 1 and bad.page_step() == 1
    assert bad.stepped(0.5, "minor+") == 0.5               # a step that is not a number: none
    assert bad.stepped(0.5, "major-") == 1.0               # (a negative step goes the other way)
    # several items (a plugin set a vector) count as Min, as None does
    assert sc.position((0.5, 0.7)) == 0 and sc.stepped((0.5, 0.7), "major+") == 0.25


def test_a_move_that_goes_nowhere_is_not_an_edit():
    """SliderScale.moved -- QSlider's SliderMove while the thumb is not down (the wheel, a style's
    absolute-set click): an edit with the position's value, except when the position is the one
    that shows the control's Value. QSlider's mousePressEvent with an absolute-set button
    (macOS's style: the left button) sets the position -- a move -- and then triggers a second
    move at the same position: one callback, not two; the wheel at either end goes nowhere."""
    rot = PL.SliderScale(0, 360, (1 / 360, 15 / 360))
    assert rot.moved(540, 0.0) == 180.0                    # the click's move: an edit ...
    assert rot.moved(540, 180.0) is None                   # ... and Qt's second one: none
    assert rot.moved(0, 0.0) is None and rot.moved(1080, 360.0) is None     # the wheel at an end
    assert rot.moved(3, 0.0) == 1.0 and rot.moved(1077, 360.0) == 359.0
    # a Value between positions (12.5 typed in the edit box: shown at round(37.5) = 38)
    assert rot.moved(38, 12.5) is None and rot.moved(39, 12.5) == 13.0
    # None (MATLAB's []), several items or NaN are shown at Min; a Value beyond the range at its end
    for v in (None, (1.0, 2.0), float("nan"), -5.0):
        assert rot.moved(0, v) is None and rot.moved(45, v) == 15.0
    assert rot.moved(1080, 400.0) is None
    flat = PL.SliderScale(1, 1)                            # no range: no move changes anything
    assert flat.moved(0, 1.0) is None and flat.moved(7, 1.0) is None
