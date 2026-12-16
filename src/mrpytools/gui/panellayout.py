"""Where the plugins' panels (core/panels.py) and their controls go in the main window, how a
slider's value maps onto a QSlider, and how a control's properties read as its widget shows them --
without Qt, so that it is tested anywhere (tests/test_panellayout.py). gui/paneldock.py and
gui/mainwindow.py draw with these.

* **The column.** MATLAB's mlrGuiSet 'dispPanel' puts every panel at x 0.75 of the figure, 0.25
  minus marginSize wide (mlrGuiSet.m:534; marginSize = 0.01, mrOpenWindow.m:43), and narrows the
  image axes and colour bar while a panel shows. The window gives the panels a column on its
  right, shown while one of its panels is visible, whose preferred (and largest) width is
  :func:`column_width` = 0.25 of the window's width. When the window is too narrow for that and
  the image pane's least width (its coordinate readout, the interrogator's popup), the column
  gives way first, down to :data:`COLUMN_MIN_WIDTH` pixels (the controls stay usable), and only
  then does the window get wider: a column fixed at 0.25 of the window would make Qt widen the
  window to fit, which widens the column, and so on -- the window would only ever grow.
* **A panel in the column.** dispPanel stacks the panels from the top: panelY starts at 1 and
  drops by the size of every visible panel added before this one; the panel goes at
  ``[0.75, panelY - size - marginSize, 0.25 - marginSize, (1 - 2 marginSize) size]`` (figure
  units) if ``panelY - size >= 0``, else it is not shown (core/panels.py disp_panel makes the
  same test for ``panel.visible``). A panel then stays where it was put: MATLAB moves no other
  panel when one is hidden or shown ('FIX, FIX, FIX - need to shift down panels below this one'
  in dispPanel, '... move up panels below this one' in hidePanel). :class:`PanelStack` keeps the
  place each panel got when it was last shown, so a hidden panel leaves its space empty as in
  MATLAB (with mlrAnatomy's single panel -- the only plugin of mrTools that adds one -- that never
  shows). :func:`panel_rect` is MATLAB's rectangle in the column's pixels: the column is as high
  as the figure (the window's central area), and the right margin (0.01 of the window's width)
  is cut off the column's width.
* **A control in a panel.** A control's Position is MATLAB's ``[x y w h]``, normalized to the
  panel's inner area (inside its border) with y from the bottom (:func:`control_rect`; 'pixels'
  units are taken as pixels from the bottom left; the other units MATLAB has -- 'characters',
  'points', 'inches', 'centimeters' -- are placed as normalized, with a warning in the log).
* **What a control's widget shows** (:func:`control_items`, :func:`control_text`,
  :func:`popup_index`, :func:`is_checked`, :func:`listbox_rows`, ...) and when an edit box's
  editing edits the control (:func:`edit_commits`: Return always, leaving the box after a
  change).
* **A slider.** MATLAB's slider Value is continuous in [Min, Max]: an arrow click moves it by
  ``SliderStep(1) * (Max - Min)``, a click in the trough by ``SliderStep(2) * (Max - Min)``,
  clipped to the range, and dragging the thumb anywhere (the plugin's callbacks round the value).
  A QSlider has integer positions: :class:`SliderScale` gives it a number of positions that is a
  multiple of both steps' denominators -- an arrow or trough click is a whole number of
  positions -- and at least 1000 (dragging as fine as 1/1000 of the range): mlrAnatomy's Alpha
  sliders (0..1, steps [0.1 0.25]) get 1000 positions, its rotation (0..360, [1 15]/360) 1080,
  its centre (-100..100, [1 10]/200) 1000. The window computes a step from the control's Value
  itself (:meth:`SliderScale.stepped`), so that the callback gets MATLAB's value, not the nearest
  position's; a move of the thumb that is not a drag (the mouse wheel) edits only when it moves
  the thumb off the Value's position (:meth:`SliderScale.moved`).
"""

from __future__ import annotations

import logging
import math
from fractions import Fraction
from typing import Optional

__all__ = ["MARGIN", "COLUMN_FRACTION", "COLUMN_MIN_WIDTH", "SLIDER_MIN_POSITIONS",
           "SLIDER_MAX_POSITIONS", "column_width", "right_margin", "control_rect", "panel_top",
           "panel_fits", "panel_rect", "PanelStack", "control_items", "control_text",
           "value_number", "popup_index", "is_checked", "listbox_rows", "listbox_value",
           "listbox_multiple", "edit_commits", "slider_positions", "SliderScale"]

log = logging.getLogger("mrpytools.gui")

#: mrOpenWindow.m:43 gui.marginSize (figure units)
MARGIN = 0.01
#: the panels' share of the figure's width (mlrGuiSet.m:534: x 0.75, width 0.25 - marginSize)
COLUMN_FRACTION = 0.25
#: the column's least width in pixels (a narrow window would squeeze the controls unreadably)
COLUMN_MIN_WIDTH = 200
#: a slider's least number of positions (dragging resolves 1/1000 of the range)
SLIDER_MIN_POSITIONS = 1000
#: a slider's most positions (steps with larger denominators fall back to the least number)
SLIDER_MAX_POSITIONS = 100000

#: Units already warned about by control_rect (once each)
_WARNED_UNITS: set = set()


def _round_half_up(x: float) -> int:
    """Round half up, ``floor(x + 0.5)`` (pixel edges: the same rule everywhere, unlike Python's
    round-half-even). Not MATLAB's round (mlab.mround: halves away from zero), hence the name."""
    return int(math.floor(x + 0.5))


# ----------------------------------------------------------------------------------------------
# the column and its panels
# ----------------------------------------------------------------------------------------------
def column_width(window_width, fraction: float = COLUMN_FRACTION,
                 minimum: int = COLUMN_MIN_WIDTH) -> int:
    """The preferred (and largest) width in pixels of the panels' column for a window
    ``window_width`` pixels wide: MATLAB's 0.25 of the figure, at least ``minimum`` (the column
    may get less, down to ``minimum``, when the window is narrower than its contents want:
    module docstring)."""
    return max(int(minimum), _round_half_up(fraction * max(0.0, float(window_width))))


def right_margin(window_width, margin: float = MARGIN) -> int:
    """MATLAB's marginSize right of a panel (0.01 of the figure's width), in pixels."""
    return _round_half_up(margin * max(0.0, float(window_width)))


def control_rect(position, width, height, units: str = "normalized") -> tuple:
    """``(x, y, w, h)`` in pixels, y from the top, of a control at ``position`` -- MATLAB's
    ``[x y w h]`` with y from the bottom, normalized to the panel's inner area (or in pixels for
    ``units`` 'pixels') -- in a panel whose inner area is ``width`` x ``height`` pixels. The edges
    are rounded (not the sizes), so controls that touch in normalized units touch on screen.
    MATLAB's other units ('characters', 'points', 'inches', 'centimeters': no plugin uses them,
    mlrAdjustGUI's addControl sets 'normalized') are placed as normalized, with a warning in the
    log (once per unit)."""
    x, y, w, h = (float(t) for t in position)
    if units == "pixels":
        left, right = _round_half_up(x), _round_half_up(x + w)
        top, bottom = _round_half_up(height - (y + h)), _round_half_up(height - y)
    else:
        if units != "normalized" and units not in _WARNED_UNITS:
            _WARNED_UNITS.add(units)
            log.warning("(panels) a control's Units %r are not supported: its Position is taken "
                        "as normalized", units)
        left, right = _round_half_up(x * width), _round_half_up((x + w) * width)
        top, bottom = _round_half_up((1.0 - (y + h)) * height), _round_half_up((1.0 - y) * height)
    return left, top, max(0, right - left), max(0, bottom - top)


def panel_top(panels, index: int) -> float:
    """MATLAB dispPanel's panelY for ``panels[index]``: 1 minus the sizes of the visible panels
    before it. ``panels``: ``(size, visible)`` pairs in the order the panels were added."""
    top = 1.0
    for size, visible in list(panels)[:index]:
        if visible:
            top -= float(size)
    return top


def panel_fits(panels, index: int) -> bool:
    """dispPanel's test: the visible panels before ``panels[index]`` leave room for it."""
    return panel_top(panels, index) - float(list(panels)[index][0]) >= 0


def panel_rect(top: float, size: float, width, height, margin_px: int = 0,
               margin: float = MARGIN) -> tuple:
    """``(x, y, w, h)`` in pixels, y from the top, of a panel of ``size`` put at panelY ``top``
    in a column ``width`` x ``height`` pixels (the column as high as MATLAB's figure): MATLAB's
    bottom ``top - size - margin`` and height ``(1 - 2 margin) size`` of the figure, the column's
    width less the right margin ``margin_px``."""
    bottom = float(top) - float(size) - margin
    h = (1.0 - 2.0 * margin) * float(size)
    y0 = _round_half_up((1.0 - (bottom + h)) * height)
    y1 = _round_half_up((1.0 - bottom) * height)
    return 0, y0, max(0, int(width) - int(margin_px)), max(0, y1 - y0)


class PanelStack:
    """Where the window shows the panels of its view, as MATLAB places them: a panel is put
    under the visible panels added before it when it is shown (:meth:`show`) and stays there
    until it is shown again -- the panels around it do not move (MATLAB's 'FIX' comments).
    Panels are any hashable keys (the window uses core/panels.py's Panel objects)."""

    def __init__(self):
        self._tops: dict = {}

    def show(self, key, panels) -> Optional[float]:
        """``key`` was shown: record and return its panelY, under the visible panels added
        before it. ``panels``: ``(key, size, visible)`` of the view's panels in the order added,
        as they are now. None (nothing recorded) when it does not fit or is not in ``panels``."""
        rows = [(size, visible) for _, size, visible in panels]
        keys = [k for k, _, _ in panels]
        if key not in keys:
            return None
        i = keys.index(key)
        if not panel_fits(rows, i):
            return None
        self._tops[key] = panel_top(rows, i)
        return self._tops[key]

    def top(self, key) -> Optional[float]:
        """The panelY ``key`` got when it was last shown (None if never)."""
        return self._tops.get(key)

    def forget(self, key) -> None:
        """``key`` is gone (its panel was removed)."""
        self._tops.pop(key, None)

    def rects(self, panels, width, height, margin_px: int = 0) -> dict:
        """``{key: (x, y, w, h)}`` of the visible panels in a column ``width`` x ``height``
        pixels. A visible panel never shown through :meth:`show` (it was there before the
        window) is placed now, as if shown in the order added."""
        out = {}
        for key, size, visible in panels:
            if not visible:
                continue
            top = self._tops.get(key)
            if top is None:
                top = self.show(key, panels)
                if top is None:                 # (core/panels.py would not have shown it)
                    continue
            out[key] = panel_rect(top, size, width, height, margin_px)
        return out


# ----------------------------------------------------------------------------------------------
# a control's properties as its widget shows them, and the user's edits
# ----------------------------------------------------------------------------------------------
def control_items(string) -> list:
    """A popup menu's or listbox's items from its String: a list as it is; a text split at '|'
    (MATLAB's 'a|b|c'); '' or None: none."""
    if string is None:
        return []
    if isinstance(string, str):
        return string.split("|") if string else []
    return [str(s) for s in string]


def control_text(string, multiline: bool = False) -> str:
    """A control's String as one text: a list joined by newlines (``multiline``: a text control,
    which MATLAB shows one item per line) or its first item (an edit box -- a single line here,
    also one MATLAB makes multi-line with Max - Min > 1 -- a button)."""
    if string is None:
        return ""
    if isinstance(string, str):
        return string
    items = [str(s) for s in string]
    if multiline:
        return "\n".join(items)
    return items[0] if items else ""


def value_number(value, default: float) -> float:
    """A Value as one number (None -- MATLAB's [] -- or several items: ``default``)."""
    if value is None or isinstance(value, tuple):
        return float(default)
    return float(value)


def _whole(value) -> Optional[int]:
    """``value`` as an int if it is a finite whole number, else None."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v) or v != int(v):
        return None
    return int(v)


def popup_index(value, count: int) -> int:
    """The 0-based item a popup's Value selects, -1 for none (a Value beyond the list -- for a
    moment while a plugin sets a new String before the Value: core/panels.py --, not a whole
    number, empty or several)."""
    if value is None or isinstance(value, tuple):
        return -1
    v = _whole(value)
    return v - 1 if v is not None and 1 <= v <= count else -1


def is_checked(value, maximum) -> bool:
    """A checkbox, radio button or toggle button shows checked when its Value is its Max."""
    return value is not None and not isinstance(value, tuple) and float(value) == float(maximum)


def listbox_rows(value) -> set:
    """The 0-based rows a listbox's Value selects: one number or several (a tuple); None
    (MATLAB's []) none. Values that are not whole numbers select nothing."""
    if value is None:
        return set()
    rows = (_whole(x) for x in (value if isinstance(value, tuple) else (value,)))
    return {r - 1 for r in rows if r is not None and r >= 1}


def listbox_value(rows):
    """The Value the selected 1-based ``rows`` of a listbox give: one row a number, several a
    tuple (in order), none None (MATLAB's [])."""
    rows = sorted(int(r) for r in rows)
    if not rows:
        return None
    return rows[0] if len(rows) == 1 else tuple(rows)


def listbox_multiple(lo, hi) -> bool:
    """MATLAB's rule: a listbox selects several items when Max - Min > 1."""
    return float(hi) - float(lo) > 1


def edit_commits(text: str, string, returned: bool) -> bool:
    """Whether the end of an edit box's editing edits the control (core/panels.py user_edit, then
    its Callback): after Return always (``returned``: MATLAB runs an edit box's Callback on
    Return), after leaving the box only if its ``text`` differs from the control's String (MATLAB:
    when it loses the focus after a change)."""
    return bool(returned) or text != control_text(string)


# ----------------------------------------------------------------------------------------------
# sliders
# ----------------------------------------------------------------------------------------------
def _simple_fraction(x: float, max_denominator: int = 1000) -> Optional[Fraction]:
    """``x`` as a fraction with a denominator up to ``max_denominator`` if it is one (to 1e-9),
    else None."""
    if not (x > 0) or not math.isfinite(x):
        return None
    f = Fraction(x).limit_denominator(max_denominator)
    if f <= 0 or abs(float(f) - x) > 1e-9 * max(1.0, abs(x)):
        return None
    return f


def slider_positions(step=(0.01, 0.1), minimum: int = SLIDER_MIN_POSITIONS,
                     maximum: int = SLIDER_MAX_POSITIONS) -> int:
    """The number of integer positions of a QSlider showing MATLAB's continuous Value with
    SliderStep ``step`` ([minor major], fractions of Max - Min): the least common multiple of the
    steps' denominators, multiplied up to at least ``minimum`` (an arrow and a trough click are
    whole numbers of positions; dragging resolves 1/``minimum`` of the range); ``minimum`` when a
    step is not a simple fraction or the multiple would pass ``maximum``."""
    den = 1
    for s in step:
        f = _simple_fraction(float(s))
        if f is None:
            return int(minimum)
        den = den * f.denominator // math.gcd(den, f.denominator)
        if den > maximum:
            return int(minimum)
    n = den * max(1, -(-int(minimum) // den))           # (ceil(minimum / den) multiples)
    return n if n <= maximum else den


class SliderScale:
    """MATLAB's slider -- Value in [``lo``, ``hi``] = [Min, Max], SliderStep ``step`` -- on a
    QSlider's integer positions 0..:attr:`positions` (module docstring)."""

    def __init__(self, lo=0.0, hi=1.0, step=(0.01, 0.1)):
        self.lo, self.hi = float(lo), float(hi)
        minor, major = (float(s) for s in step)
        self.step = (minor, major)
        self.positions = slider_positions(self.step)

    @property
    def span(self) -> float:
        """Max - Min (no range: 0)."""
        return max(0.0, self.hi - self.lo)

    def position(self, value) -> int:
        """The position showing ``value`` (clipped to the range; None -- MATLAB's [] -- several
        items or NaN at Min)."""
        value = value_number(value, self.lo)
        if self.span <= 0 or math.isnan(value):
            return 0
        v = min(max(value, self.lo), self.hi)
        return min(self.positions,
                   max(0, _round_half_up((v - self.lo) / self.span * self.positions)))

    def value(self, position) -> float:
        """The Value at ``position`` (Min and Max exactly at the ends)."""
        p = int(position)
        if self.span <= 0 or p <= 0:
            return self.lo
        if p >= self.positions:
            return self.hi
        return self.lo + self.span * p / self.positions

    def moved(self, position, value) -> Optional[float]:
        """The Value a move of the thumb to ``position`` that is not a drag sets (QSlider's
        SliderMove with the thumb not down: the mouse wheel, or a click with a style's
        absolute-set button), ``value`` being the control's Value; None -- no edit -- when
        ``position`` is the one that shows ``value``, or the slider has no range: the move changes
        nothing. Qt reports such moves: a click with an absolute-set button reports its move twice
        (QSlider's mousePressEvent sets the position, which triggers a move, then triggers
        another), and the wheel at either end of the range reports a move that goes nowhere."""
        p = int(position)
        if self.span <= 0 or p == self.position(value):
            return None
        return self.value(p)

    def _step_positions(self, fraction: float) -> int:
        if not math.isfinite(fraction) or fraction <= 0:
            return 1
        return max(1, _round_half_up(fraction * self.positions))

    def single_step(self) -> int:
        """An arrow click in positions."""
        return self._step_positions(self.step[0])

    def page_step(self) -> int:
        """A trough click in positions."""
        return self._step_positions(self.step[1])

    def stepped(self, value, kind: str) -> float:
        """The Value after MATLAB's step ``kind`` from ``value``: 'minor+' / 'minor-' (an
        arrow: SliderStep(1) * (Max - Min)), 'major+' / 'major-' (the trough: SliderStep(2) *
        (Max - Min)), clipped to [Min, Max]; 'min' / 'max' (the Home / End keys) the ends.
        ``value`` None (MATLAB's []), several items or NaN counts as Min, a step that is not a
        number as 0."""
        if kind == "min":
            return self.lo
        if kind == "max":
            return self.hi
        if kind not in ("minor+", "minor-", "major+", "major-"):
            raise ValueError(f"unknown slider step {kind!r}")
        v = value_number(value, self.lo)
        if math.isnan(v):
            v = self.lo
        d = (self.step[0] if kind.startswith("minor") else self.step[1]) * self.span
        if not math.isfinite(d):
            d = 0.0
        v = v + d if kind.endswith("+") else v - d
        return min(max(v, self.lo), self.hi)
