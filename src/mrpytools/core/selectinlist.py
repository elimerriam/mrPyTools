"""selectInList (mrLoadRet/GUI/selectInList.m): the user picks some of a view's scans, overlays,
analyses, base anatomies, ROIs or groups in a list -- MATLAB's buttondlg, here
``mlr.ui.select_from_list`` -- with an 'All' entry when there is more than one.

    numbers = select_in_list(v, kind, title=None, preselected=<the current one>, group_num=None)

ported line by line:

* ``kind`` (MATLAB's type, any case): 'scans' / 'scan' -- '<n>:<description> (<tseries file>)'
  for each scan of ``group_num`` (None: the current group) --, 'overlays' / 'overlay',
  'analyses' / 'analysis', 'bases' / 'base', 'rois' / 'roi', 'groups' / 'group' (their names).
  Another kind warns "(selectInList) Unknown type '<kind>'" and returns None; nothing to choose
  from warns '(selectInList) No <Scans|Overlays|Analysis|Bases|ROIs|Groups> found!' and returns
  None, without a dialog (MATLAB's ``[]``).
* ``title``: None or empty -- '' or ``[]``, which ieNotDefined takes as not given -- is
  'Choose <Scans|Overlays|Analysis|...>'.
* ``preselected``: left out, the current scan / overlay / analysis / base / ROI(s) / group
  (viewGet 'currentScan' & co. -- for scans the *current group's* current scan, whichever group
  is listed, as in MATLAB); given -- even empty -- as given. The entries ticked at first are
  those numbers, and only when none of them is 0 (``if ~nnz(~preselected)``); a number beyond
  the list ('All' included) is not ticked, as in MATLAB (its preselection vector grows past the
  list, but buttondlg reads only the first numel(names) of it: buttondlg.m:30-33, 113).
* The answer: the numbers chosen, ascending; 'All' chosen gives every number; ``[]`` when OK was
  pressed with nothing chosen (buttondlg's 1 x 0); None for Cancel (its 0 x 0) -- and without a
  GUI, which answers ``default`` (None: nothing), or :data:`PRESELECTED` for the entries ticked
  --; ``closed`` (None unless given) when the dialog was closed with the window's close button
  (buttondlg's 0 x 1, which glmAnalysisGUI, applyMotionCompTransform and computeImageSNR's grey
  matter list tell from Cancel).
  How the dialog ended is read from core/paramsinfo.py ``last_dialog_end`` (QtUI notes it).

What differs from MATLAB on purpose:

* A group without scans: MATLAB never defines ``names`` and fails at ``length(names)``; here it
  is the zero check MATLAB intends -- the warning '(selectInList) No Scans found!'.
* A preselected number that is not a positive integer (0.5, -1, NaN) is not ticked: MATLAB
  fails at ``preselection(preselected) = 1`` (selectInList.m:96; at ``~preselected``, :95, for
  NaN).

Kept: a scan entry is MATLAB's ``sprintf('%i:%s (%s)', i, description, tSeriesFile)``
(:func:`scan_entry`): an empty text description fills its %s with nothing -- '1: (run01.nii)'
--, while an empty *number* (a description ``[]``) gives sprintf no value, so the file name
takes the first %s and the text stops at the second -- '1:run01.nii ('.

The callers: analysis/glmv2/dialogs.py (``_select_scans``: the scan list of glmAnalysisGUI),
analysis/applymotioncomp.py, analysis/concat.py (concatTSeries' 'Select Scans') and
analysis/tsstats.py (timeSeriesStats' scan list; both plain lists without 'All' until 2026-12-16),
roi/transform.py, roi/commands.py (Save Many, Remove Many),
edit/objects.py (View > Remove Many, GLM_v2's Copy overlay(s)... and Paste Overlay),
edit/overlay.py (Set many overlays), the GLM_v2 interrogators (plot/glmv2_interrogators.py
``select_in_list`` is this function); through :func:`select_scans` (a list, ``[]`` for every
empty answer) the Plots menu's 'Select Scan' items (plot/plots.py), File > Import > Overlay
(edit/imports.py), Copy scan(s)... and Delete Scans (edit/scans.py). :func:`scan_entry` alone:
importGroupScans' list of the other session's scans (edit/imports.py), selectScans' in pRFGUI
(analysis/prf/gui.py) and concatTSeries' warp base-scan popup. Not to be confused with
roi/commands.py ``select_in_list(title, items, preselected)``: a plain list of items through
``mlr.ask``, without 'All' or warnings (the event-related analyses' scan lists still use it:
docs/differences, "The event-related dialogs").
"""

from __future__ import annotations

import numpy as np

from ..io.matfile import is_empty
from .mlr import mlr
from .paramsinfo import DIALOG_CLOSED, DIALOG_OK, last_dialog_end, reset_dialog_end
from .view import view_get

__all__ = ["select_in_list", "select_scans", "list_entries", "scan_entry", "KINDS", "UNSET",
           "PRESELECTED"]


class _Marker:
    def __init__(self, name):
        self._name = name

    def __repr__(self):
        return self._name


#: ``preselected`` left out (MATLAB's ``~exist('preselected','var')``): the current one(s).
UNSET = _Marker("UNSET")
#: ``default=PRESELECTED``: without a GUI the list answers with the entries it ticks.
PRESELECTED = _Marker("PRESELECTED")

#: selectInList's types: lower-case name -> (the name its title and warnings use, the viewGet of
#: the names -- None for scans --, the viewGet of the current number)
KINDS = {}
for _names, _entry in ((("scans", "scan"), ("Scans", None, "currentScan")),
                       (("overlays", "overlay"), ("Overlays", "overlayNames", "currentOverlay")),
                       (("analyses", "analysis"), ("Analysis", "analysisNames", "currentAnalysis")),
                       (("bases", "base"), ("Bases", "baseNames", "currentBase")),
                       (("rois", "roi"), ("ROIs", "roiNames", "currentROI")),
                       (("groups", "group"), ("Groups", "groupNames", "currentGroup"))):
    for _n in _names:
        KINDS[_n] = _entry
del _names, _entry, _n


def _sprintf_value(x):
    """A viewGet value as sprintf takes it: a text -- even '' -- is one value (an empty text
    prints nothing); an empty number (``[]``, read here as None or an empty array) is none."""
    if isinstance(x, str):
        return x
    if x is None or is_empty(x):
        return None
    return str(x)


def scan_entry(i, description, tseries_file) -> str:
    """``sprintf('%i:%s (%s)', i, description, tSeriesFile)`` as MATLAB writes it. An empty text
    fills its %s with nothing -- '1: (run01.nii)', '1: ()' -- (his MATLAB, 2026-12-05:
    ``sprintf('[%s|%s]', '', 'x')`` is '[|x]'). An empty number has no value for sprintf, which
    takes the values of its arguments in turn, so with a description ``[]`` the file name fills
    the first %s and the text stops before the %s left without a value -- '1:run01.nii (' (and
    '1:' when both are empty numbers)."""
    values = [s for s in (_sprintf_value(description), _sprintf_value(tseries_file))
              if s is not None]
    if len(values) == 2:
        return "%i:%s (%s)" % (int(i), values[0], values[1])
    if len(values) == 1:
        return "%i:%s (" % (int(i), values[0])
    return "%i:" % int(i)


def list_entries(v, kind, group_num=None):
    """selectInList.m:14-47: ``(type, names, current)`` -- the name the title and the warnings
    use ('Scans', 'ROIs', ...), the entries of the list (without 'All') and the viewGet of the
    current number -- or None for an unknown kind (after MATLAB's warning)."""
    entry = KINDS.get(str(kind).lower())
    if entry is None:
        mlr.warn(f"(selectInList) Unknown type '{kind}'")
        return None
    label, names_get, current = entry
    if names_get is None:                                 # scans
        if group_num is None or is_empty(group_num):      # ieNotDefined('groupNum')
            group_num = view_get(v, "currentGroup")
        n = view_get(v, "nScans", group_num)
        n = 0 if is_empty(n) else int(n)
        names = [scan_entry(i, view_get(v, "description", i, group_num),
                            view_get(v, "tSeriesFile", i, group_num)) for i in range(1, n + 1)]
    else:
        names = view_get(v, names_get)
        names = [] if is_empty(names) else [str(s) for s in names]
    return label, names, current


def _numbers(x) -> list:
    """MATLAB numbers (a scalar, a vector, [] or None) as a list of floats, in order."""
    if x is None or is_empty(x):
        return []
    return [float(t) for t in np.ravel(np.asarray(x, dtype=float), order="F")]


def select_in_list(v, kind, title=None, preselected=UNSET, group_num=None, *, default=None,
                   closed=None):
    """``numberList = selectInList(thisView, type, title, preselected, groupNum)``: the 1-based
    numbers chosen in the list of the view's ``kind`` (module docstring) -- ascending, every one
    for 'All' --, ``[]`` for OK with nothing chosen, None for Cancel (or when there is nothing to
    choose from, after the warning), ``closed`` for the window's close button. ``default``: what
    a dialog without a GUI answers -- None (nothing) or :data:`PRESELECTED` (the entries
    ticked); the answer is then read as the dialog's."""
    entries = list_entries(v, kind, group_num)
    if entries is None:
        return None
    label, names, current = entries
    n = len(names)
    if n == 0:                                            # selectInList.m:52-57
        mlr.warn(f"(selectInList) No {label} found!")
        return None
    if is_empty(title):                                   # ieNotDefined('title'): [] and '' too
        title = "Choose " + label
    if preselected is UNSET:                              # ~exist('preselected','var')
        preselected = view_get(v, current)
    items = names + (["All"] if n > 1 else [])            # a line for all
    pre = _numbers(preselected)
    ticked = []
    if all(p != 0 for p in pre):                          # if ~nnz(~preselected)
        ticked = [int(p) for p in pre                     # (in the order given)
                  if np.isfinite(p) and p == int(p) and 1 <= p <= len(items)]
    if default is PRESELECTED:
        default = list(ticked)
    reset_dialog_end()
    chosen = mlr.ui.select_from_list(str(title), items, ticked, default=default)
    if chosen is None:
        end = last_dialog_end()
        if end == DIALOG_CLOSED:                          # buttondlg's 0 x 1
            return closed
        if end == DIALOG_OK:                              # OK, nothing chosen: 1 x 0
            return []
        return None                                       # Cancel: 0 x 0
    chosen = sorted({int(c) for c in np.ravel(np.asarray(chosen, dtype=float))})
    if n > 1 and (n + 1) in chosen:                       # 'All'
        return list(range(1, n + 1))
    return [c for c in chosen if 1 <= c <= n]


def select_scans(v, group_num=None, title=None) -> list:
    """``selectInList(view, 'scans')`` -- or with a ``title`` (Copy scan(s)...: 'Select Scans to
    copy'), or for the scans of ``group_num`` (None: the current group) -- as its callers that
    only test ``isempty`` use it: the Plots menu's 'Select Scan' items (mrLoadRetGUI.m),
    importOverlay, GLM_v2's Copy scan(s)... and deleteScans. :func:`select_in_list` with the
    current scan ticked, as a list: the scan numbers chosen, every one for 'All', or ``[]`` for
    Cancel, the close button, OK with nothing chosen, a group without scans (after selectInList's
    warning) and a dialog without a GUI.

    (Until 2026-12-15 plot/plots.py had its own copy, which edit/imports.py and edit/scans.py
    imported from the plot layer; it wrote a scan whose description is MATLAB's ``[]`` as
    '1:None (run01.nii)' where selectInList's sprintf gives '1:run01.nii ('.)"""
    return select_in_list(v, "scans", title, group_num=group_num) or []
