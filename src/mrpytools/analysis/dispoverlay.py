"""mrDispOverlay (mrLoadRet/Analysis/QuickAnalysis/mrDispOverlay.m, Justin Gardner, 2007) and
getMLRView (mrLoadRet/View/getMLRView.m): maps computed in a script shown as overlays in the
mrLoadRet window -- which the call opens, as MATLAB's starts mrLoadRet --, or installed into a
view, into the view's current analysis or into an analysis passed in, and saved when asked.

The help is :func:`mr_disp_overlay`'s docstring (``help(mr_disp_overlay)``, or call it with
fewer than three arguments, as MATLAB's ``mrDispOverlay`` prints its help); the user guide
docs/mr_disp_overlay.md shows the workflow by task, with maps computed from a session's time
series. :func:`get_mlr_view` returns the open window's view; :func:`wait_for_windows` waits until
the windows are closed (a script that made several calls with ``block=False``). ``mrDispOverlay``
and ``getMLRView`` are the same functions under MATLAB's names. The terminal command ``mrpytools
disp-overlay`` (cli.py) shows NIfTI maps made by other programs: :func:`load_overlay_maps` reads
and checks them as File > Import > Overlay does (edit/imports.py).

This module has no Qt: the window is opened by gui/show.py (imported only when a window is to
open; without PySide6 the overlays go into a new view, which is returned, with a warning).
The decisions -- whether a window opens (:func:`display_mode`), whether the call then waits for
it (:func:`event_loop_plan`, :func:`ipython_state`, ``_after_install``) and what Ctrl-C does
while it waits (``_Interrupts``) -- are made here, so that they are tested without Qt; so is
every refusal (``_plan``: before anything is opened or installed). The deviations from MATLAB
are listed at the end of the help and in docs/differences.md, "mrDispOverlay in the window
(2026-12-07)".
"""

from __future__ import annotations

import inspect
import os
import sys
import threading

import numpy as np

from ..core.mlr import check_writable, mlr, mr_globals
from ..core.mlrutil import datestr_now, fix_bad_chars, mr_str2num
from ..core.view import View, delete_view, new_view, view_get, view_set
from ..core.viewget_analysis import MatlabError
from ..io.matfile import MatStruct, MatStructArray, is_empty
from ..mlab import cell_row, hot, num2str

__all__ = ["mr_disp_overlay", "mrDispOverlay", "get_mlr_view", "getMLRView", "wait_for_windows",
           "OPTIONS", "KEYWORD_ALIASES", "evalargs", "display_mode", "event_loop_plan",
           "ipython_state", "load_overlay_maps", "map_name", "UNSET",
           "WINDOW", "REFRESH", "HIDDEN", "TEMPORARY", "KEPT",
           "RUNNING", "BLOCK", "RETURN", "IPYTHON", "ENABLE"]


class _Marker:
    def __init__(self, name):
        self._name = name

    def __repr__(self):
        return self._name


#: an argument left out (MATLAB's nargin < 3: the help is printed)
UNSET = _Marker("UNSET")

#: the options mrDispOverlay reads, by their MATLAB names (evalargs' names)
OPTIONS = ("overlayName", "overlayNames", "cmap", "colormapType", "range", "clip", "interrogator",
           "analName", "d", "params", "saveName")

#: the snake_case keywords, the same options
KEYWORD_ALIASES = {"overlay_name": "overlayName", "overlay_names": "overlayNames",
                   "colormap_type": "colormapType", "anal_name": "analName",
                   "save_name": "saveName"}

#: MATLAB's mrDispOverlay variables that an option string of that name changes there (evalargs
#: assigns it in mrDispOverlay's workspace), with how the same is given here
_ARGUMENT_HINTS = {"overlay": "give the maps as the first argument",
                   "scanNum": "give the scans as the second argument",
                   "groupNum": "give the group (or the analysis) as the third argument",
                   "v": "give the view as the fourth argument"}

# -- display modes (display_mode) -------------------------------------------------------------
#: no view given and nothing to keep it from showing: the mrLoadRet window opens (MATLAB's
#: ``v = mrLoadRet``)
WINDOW = "window"
#: the view given has a window: install, then redraw that window (MATLAB's fignum branch)
REFRESH = "refresh"
#: the view given has no window: install into it
HIDDEN = "hidden"
#: no view given, with saveName or show=False (MATLAB's nargout >= 2): a new view, deleted at
#: the end
TEMPORARY = "temporary"
#: the window could not open (no PySide6): a new view, kept and returned
KEPT = "kept"

# -- what happens once the window is open (event_loop_plan) ------------------------------------
#: Qt's event loop is running already -- this code runs inside it: the mrLoadRet program's (a
#: plugin, an analysis, a graph window's callback): return at once, never a second loop.
#: (Jupyter's Qt loop is not one: ipykernel leaves it when a message arrives, so a cell runs
#: outside it -- ipython_state 'qt' decides there.)
RUNNING = "running"
#: wait in Qt's event loop until the session's windows are closed (a plain script)
BLOCK = "block"
#: return at once (block=False)
RETURN = "return"
#: IPython runs Qt's event loop between prompts (%gui qt; ipykernel between cells): return, the
#: window stays live
IPYTHON = "ipython"
#: IPython without a GUI event loop: turn Qt's on (as %gui qt does), then return
ENABLE = "enable"

#: IPython event-loop names that are no GUI event loop (ipykernel's matplotlib backends that run
#: no loop of their own included)
_NO_GUI_LOOPS = ("", "inline", "webagg", "agg", "none", "nbagg", "notebook", "ipympl", "widget")


# ----------------------------------------------------------------------------------------------
# MATLAB's option strings: evalargs
# ----------------------------------------------------------------------------------------------
def evalargs(args) -> list:
    """MATLAB's ``eval(evalargs(varargin))`` as mrDispOverlay runs it (alwaysUseNextArg 1, no
    list of valid names): the (name, value) pairs it assigns, in order -- the last assignment of
    a name is the one that counts, and 'params.x' sets a field of params.

    * ``'name=value'``: the name is the text before the first '='; the value is the number
      mrStr2num reads from the text after it (``'range=[0 1]'``, ``'clip=-1'``), else, when the
      text after the '=' starts with a quote, MATLAB's ``eval`` of it (``"overlayName='my
      map'"``), else the text itself (``'overlayName=r2'``, ``'saveName=myAnal'``). Nothing
      after the '=' is an error, as in MATLAB (an index out of bounds there). (MATLAB itself
      evaluates ``name=value`` whenever mrStr2num reads a number: ``'clip=0.1 -0.1'`` is 0.1
      minus 0.1 = 0 there and ``'range=-1 1'`` a syntax error, where the numbers are read here
      -- [0.1 -0.1], [-1 1] --; and a text MATLAB's str2num evaluates but the port's does not,
      ``'x=1:3'``, stays the text '1:3' here: docs/differences.md.)
    * ``'name', value``: a name without '=' takes the next argument as its value, whatever it is
      -- a text too, even one holding an '=' (alwaysUseNextArg) --; the last argument alone is
      1.
    * an argument that is no text and not taken as a value is skipped without a word."""
    out = []
    args = list(args)
    skip = False
    for i, a in enumerate(args):
        if skip:
            skip = False
            continue
        if isinstance(a, str) and "=" in a:
            eq = a.index("=")
            name, text = a[:eq], a[eq + 1:]
            if text == "":
                raise ValueError(f"(evalargs) {a!r}: nothing after the '=' (MATLAB's evalargs "
                                 "fails there: an index out of bounds)")
            num = mr_str2num(text)
            if not is_empty(num):
                value = num
            elif text[0] == "'":
                value = _eval_quoted(text, a)
            else:
                value = text
            out.append((name, value))
        elif isinstance(a, str):
            if i + 1 < len(args):
                out.append((a, args[i + 1]))
                skip = True
            else:
                out.append((a, 1.0))
    return out


def _eval_quoted(text, arg):
    """MATLAB's ``eval`` of a quoted value (combine/mexpr.py's evaluator)."""
    from ..combine import builtins as B
    from ..combine.mexpr import MatlabExprError, evaluate
    try:
        value = evaluate(text, resolve=B.BUILTINS.get)
    except MatlabExprError as e:
        raise ValueError(f"(evalargs) Could not evaluate {arg!r}: {e}") from e
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    return value


def _set_dotted(params, path, value, name):
    """``params.a.b = value`` (MATLAB's assignment from 'params.a.b', value): a copy of params
    (MATLAB's value semantics) with the field set; params not yet set is a new struct."""
    if params is None or (not isinstance(params, (MatStruct, dict)) and is_empty(params)):
        root = MatStruct()
    elif isinstance(params, dict):
        root = MatStruct(dict(params))
    elif isinstance(params, MatStruct):
        root = params.copy(deep=False)
    else:
        raise TypeError(f"(mrDispOverlay) {name!r}: params is not a struct (MATLAB: dot indexing "
                        "is not supported for variables of this type)")
    node = root
    for key in path[:-1]:
        child = node.get(key) if key in node else None
        if child is None or (not isinstance(child, (MatStruct, dict)) and is_empty(child)):
            child = MatStruct()
        elif isinstance(child, dict):
            child = MatStruct(dict(child))
        elif isinstance(child, MatStruct):
            child = child.copy(deep=False)
        else:
            raise TypeError(f"(mrDispOverlay) {name!r}: params.{key} is not a struct")
        node[key] = child
        node = child
    node[path[-1]] = value
    return root


def _unknown_option(name):
    """A name an option string sets that mrDispOverlay does not read: a port line, ignored.
    (MATLAB's evalargs sets such a variable in mrDispOverlay's workspace without a word; for its
    own arguments that changes the call.)"""
    hint = _ARGUMENT_HINTS.get(name)
    if hint is not None:
        mlr.disp(f"(mrDispOverlay) {name} is an argument of MATLAB's mrDispOverlay, which an "
                 f"option string sets all the same (MATLAB's call changes); ignored here: {hint}")
    else:
        mlr.disp(f"(mrDispOverlay) {name} is not an option of mrDispOverlay: ignored (MATLAB's "
                 f"evalargs sets a variable {name} that mrDispOverlay does not read)")


def _options(args, keywords) -> dict:
    """The options of a call: MATLAB's option strings (``args``) then the keywords, assigned in
    that order (a later one wins; 'params.x' and 'params' build one struct), each by its MATLAB
    name; an empty value is no value (MATLAB's ieNotDefined: 'range', [] gives the default)."""
    pairs = evalargs(args)
    for key, value in keywords.items():
        name = KEYWORD_ALIASES.get(key, key)
        if name not in OPTIONS:
            raise TypeError(f"(mrDispOverlay) unknown option(s): {key} (known: "
                            f"{', '.join(OPTIONS)}, or {', '.join(KEYWORD_ALIASES)}; and show, "
                            "block, fix_interrogator)")
        pairs.append((name, value))
    opts = {}
    for name, value in pairs:
        if name == "params" or name.startswith("params."):
            if name == "params":
                opts["params"] = value
            else:
                opts["params"] = _set_dotted(opts.get("params"), name.split(".")[1:], value,
                                             name)
        elif name in OPTIONS:
            opts[name] = value
        else:
            _unknown_option(name)
    return {k: val for k, val in opts.items()
            if isinstance(val, (MatStruct, dict)) or not is_empty(val)}


# ----------------------------------------------------------------------------------------------
# the decisions: a window or not; wait or not
# ----------------------------------------------------------------------------------------------
def _has_window(v) -> bool:
    """``~isempty(viewGet(v,'fignum'))``: the view is a window's."""
    return not is_empty(v.s.get("figure"))


def display_mode(v, save_name=None, show=None) -> str:
    """Where the overlays go (mrDispOverlay.m:86-105; module constants): with a view, into it --
    :data:`REFRESH` when it has a window, else :data:`HIDDEN` --; without one (None, MATLAB's
    []), a new view: :data:`TEMPORARY` (deleted at the end) with a save name or ``show=False``
    (MATLAB's ``nargout >= 2``, which Python cannot tell), else :data:`WINDOW` (MATLAB's
    ``mrLoadRet``). ``show=True`` opens the window also with a save name (MATLAB's saveName call
    first, then the window); with a view that has no window it is refused (ValueError)."""
    if v is not None:
        if _has_window(v):
            return REFRESH
        if show is True:
            raise ValueError("(mrDispOverlay) show=True: the view passed in has no window -- pass "
                             "v=None to open one, or the window's view (get_mlr_view())")
        return HIDDEN
    if show is False:
        return TEMPORARY
    if save_name is not None and not is_empty(save_name) and show is not True:
        return TEMPORARY
    return WINDOW


def _ipython_loop():
    """``(state, loop)``: :func:`ipython_state` and the name of IPython's active event loop
    ('' for none, None outside IPython)."""
    mod = sys.modules.get("IPython")
    get = getattr(mod, "get_ipython", None) if mod is not None else None
    if get is None:
        return None, None
    try:
        shell = get()
    except Exception:  # noqa: BLE001  (an IPython half shut down)
        return None, None
    if shell is None:
        return None, None
    loop = getattr(shell, "active_eventloop", None)
    name = "" if loop is None else str(loop).strip().lower()
    app = getattr(shell, "parent", None)
    if app is not None and getattr(app, "interact", True) is False:
        return "script", name
    if name in _NO_GUI_LOOPS:
        return "off", name
    return ("qt" if name.startswith("qt") else "other"), name


def ipython_state():
    """Whether this runs in IPython, and with which event loop: None (not in IPython), 'qt' (IPython
    runs Qt's event loop between prompts: %gui qt, %matplotlib qt; Jupyter's kernel between
    cells), 'off' (no GUI event loop -- also ipykernel's inline, notebook / nbagg and ipympl /
    widget matplotlib backends), 'other' (another toolkit's: osx -- what pyplot turns on with
    matplotlib's default macosx backend on a Mac --, tk, wx, gtk, ...), 'script' (IPython
    running a file without -i: it ends with the file). Looks at an IPython already imported only
    (sys.modules)."""
    return _ipython_loop()[0]


def event_loop_plan(block=None, *, loop_running=False, ipython=None) -> str:
    """What the call does once its window is open (module constants): Qt's event loop running
    already -- this code runs inside it: the mrLoadRet program's (a plugin, an analysis, a
    callback) -- :data:`RUNNING` (return; never a second loop, whatever ``block`` says); else
    ``block=True`` :data:`BLOCK`, ``block=False`` :data:`RETURN`; else (``block=None``) by
    ``ipython`` (:func:`ipython_state`): 'qt' :data:`IPYTHON` (return: the window stays live,
    the prompt returns -- MATLAB's behaviour; in Jupyter too: ipykernel leaves Qt's loop when a
    message arrives, so a cell does not run inside it, and runs it again between cells), 'off'
    :data:`ENABLE` (turn Qt's event loop on in IPython, then return), anything else -- not
    IPython (a script, ``python -c``, the plain ``python`` prompt), IPython running a file,
    IPython with another toolkit's loop -- :data:`BLOCK` (wait until the window is closed, as
    matplotlib's show())."""
    if loop_running:
        return RUNNING
    if block is True:
        return BLOCK
    if block is False:
        return RETURN
    if ipython == "qt":
        return IPYTHON
    if ipython == "off":
        return ENABLE
    return BLOCK


def _display_unavailable():
    """Why no window can open in this process, or None: on Linux without a display (neither
    DISPLAY nor WAYLAND_DISPLAY, no off-screen Qt platform, no QApplication yet) Qt would end
    the whole process when the application is made -- a fatal error, not an exception."""
    if not sys.platform.startswith("linux"):
        return None
    platform = os.environ.get("QT_QPA_PLATFORM", "").split(":")[0].strip().lower()
    if platform and platform not in ("xcb", "wayland"):
        return None                       # (offscreen, minimal, vnc, eglfs, ...)
    if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
        return None
    widgets = sys.modules.get("PySide6.QtWidgets")
    app = getattr(widgets, "QApplication", None) if widgets is not None else None
    if app is not None and app.instance() is not None:
        return None
    return "there is no display (neither DISPLAY nor WAYLAND_DISPLAY is set)"


def _gui_backend(quiet=False):
    """gui/show.py (the window's side), or None -- with a warning, unless ``quiet`` (a window
    is open already: only its module is wanted) -- when it cannot be imported (PySide6 or vispy
    missing: the 'gui' extra) or no window can open here (no display)."""
    try:
        from ..gui import show
    except ImportError as e:
        if not quiet:
            mlr.warn("(mrDispOverlay) The mrLoadRet window cannot open: the GUI cannot be "
                     f"imported ({e}) -- in the venv: pip install -e '.[gui]'. The overlays are "
                     "installed in a new view without a window, which is returned.")
        return None
    reason = _display_unavailable()
    if reason is not None:
        if not quiet:
            mlr.warn(f"(mrDispOverlay) The mrLoadRet window cannot open: {reason}. The overlays "
                     "are installed in a new view without a window, which is returned.")
        return None
    return show


def _main_thread(what):
    """Refuse (RuntimeError) a call from another thread than the main one that would ``what``
    (open, redraw or wait for) a window: Qt's windows live in the main thread."""
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError(f"(mrDispOverlay) Called from a thread other than the main thread: it "
                           f"would {what} the mrLoadRet window, which only the main thread may "
                           "(Qt's windows live there) -- call it from the main thread, or pass a "
                           "view without a window (new_view()) or show=False")


def _after_install(backend, block, *, opened) -> bool:
    """What the call does once the overlays are installed -- the window just opened
    (``opened``), or the window of the view passed in redrawn --: return at once, or wait until
    the session's windows are closed (``backend``: gui/show.py's loop_running,
    enable_ipython_qt and wait_for_windows). A window just opened follows
    :func:`event_loop_plan`; a window redrawn waits only with ``block=True`` (and never inside
    a running event loop). Returns True when it waited (the windows are closed then, and the
    session with them)."""
    if not opened and block is not True:
        return False
    state, loop = _ipython_loop()
    plan = event_loop_plan(block, loop_running=backend.loop_running(), ipython=state)
    if plan == RUNNING:
        if block is True:
            mlr.disp("(mrDispOverlay) block=True not followed: Qt's event loop is running "
                     "already (the window stays open)")
        return False
    if plan in (RETURN, IPYTHON):
        return False
    _main_thread("wait for")
    if plan == ENABLE:
        if backend.enable_ipython_qt():
            mlr.disp("(mrDispOverlay) Qt's event loop turned on in IPython (as %gui qt does): "
                     "the window stays live while the prompt waits")
            return False
        mlr.disp("(mrDispOverlay) Qt's event loop could not be turned on in IPython: waiting "
                 "until the mrLoadRet window is closed (%gui qt before the call gives a live "
                 "window and prompt)")
    elif block is None and state == "other":
        mlr.disp(f"(mrDispOverlay) IPython runs another toolkit's event loop ({loop}), not Qt's, "
                 "and refuses %gui qt while it runs: waiting until the mrLoadRet window is "
                 "closed. For a live window and prompt: %matplotlib qt before plotting, or %gui "
                 "(no argument: turns that loop off) then %gui qt")
    backend.wait_for_windows()
    return True


class _Interrupts:
    """Ctrl-C while a call waits for its window (gui/show.py wait_for_windows installs this as
    the SIGINT handler): the first asks the windows to close -- File > Quit of the asking window,
    run by the event loop (``later``: Qt's single-shot timer) --; a second stops the wait at once
    (``stop``: the waiting loop's quit), the windows left as they are -- except while a modal
    dialog is open: its own event loop runs until it is answered, and the wait ends then.
    ``count`` > 0 when the wait ends: KeyboardInterrupt is raised. ``say`` prints a line
    (stderr). No Qt here: the tests drive it with fakes."""

    def __init__(self, *, later, quit_windows, stop, say):
        self.later, self.quit_windows, self.stop, self.say = later, quit_windows, stop, say
        self.count = 0

    def __call__(self, signum=None, frame=None):
        self.count += 1
        if self.count == 1:
            self.say("\n(mrLoadRet) Ctrl-C: closing the mrLoadRet window(s) (File > Quit)")
            self.later(self._quit)
        else:
            self.stop()

    def _quit(self):
        if not self.quit_windows():
            self.say("(mrLoadRet) The window did not close (see its status bar): Ctrl-C again "
                     "to stop waiting (while a dialog is open: once it is answered)")


def wait_for_windows() -> bool:
    """wait_for_windows()

    Wait until every mrLoadRet window open in this process is closed -- Qt's event loop runs
    meanwhile, so the windows are live --: the end of a script that showed its maps with
    several ``mr_disp_overlay(..., block=False)`` calls (a script ends with its last line, and
    its windows with it)::

        mr_disp_overlay(m1, 1, 2, block=False)                   # the window opens
        mr_disp_overlay(m2, 1, 2, get_mlr_view(), overlayName="second")
        wait_for_windows()                                       # until it is closed

    Closing the last window is mrQuit (mrLastView.mat saved unless the session is read-only, the
    session closed). Ctrl-C in the terminal closes the windows (File > Quit of the asking
    window), then KeyboardInterrupt; Ctrl-C again stops waiting at once, the windows left open
    -- except while a modal dialog is open (the wait ends when it is answered).

    Returns True when it waited; False at once when no window is open -- also without PySide6:
    nothing to wait for -- or when Qt's event loop is running already (the mrLoadRet program's
    own code, a plugin's: never a second loop; a line says so). Only from the main thread. No Qt
    in this module: gui/show.py does the waiting."""
    if not any(_has_window(w) for w in mlr.live_views()):
        return False
    backend = _gui_backend(quiet=True)
    if backend is None:
        return False
    if backend.loop_running():
        mlr.disp("(mrDispOverlay) wait_for_windows: Qt's event loop is running already (the "
                 "mrLoadRet program's): not waiting")
        return False
    _main_thread("wait for")
    backend.wait_for_windows()
    return True


# ----------------------------------------------------------------------------------------------
# helpers of the install
# ----------------------------------------------------------------------------------------------
def _is_number(x) -> bool:
    if isinstance(x, (bool, np.bool_, str)):
        return False
    try:
        a = np.asarray(x)
    except Exception:  # noqa: BLE001
        return False
    return a.dtype.kind in "iuf" and a.size == 1


def _texts_array(x) -> bool:
    """A numpy array of texts with at least one dimension (``np.array(['a', 'b'])``): a list of
    texts, not one char array."""
    return isinstance(x, np.ndarray) and x.dtype.kind in "US" and x.ndim >= 1


def _cell_array(x, kind) -> list:
    """cellArray(x) for the options: a cell (an object array) as its items, a numpy array of
    texts as its texts; a list or tuple as one value when it is one -- ``kind`` 'pair' (range,
    clip): a list of numbers; 'map' (cmap): a list of rows, not a list of 2-D colormaps -- else
    as its items; anything else one item."""
    if isinstance(x, np.ndarray) and x.dtype == object:
        return list(x.ravel(order="F"))
    if _texts_array(x):
        return [str(e) for e in x.ravel(order="F")]
    if isinstance(x, (list, tuple)):
        if kind == "pair" and x and all(_is_number(e) for e in x):
            return [np.asarray(x, dtype=float).reshape(1, -1)]
        if kind == "map" and x and not all(isinstance(e, (np.ndarray, str)) and
                                           (isinstance(e, str) or e.ndim == 2) for e in x):
            return [np.asarray(x, dtype=float)]
        return list(x)
    return [x]


def _pair(x):
    try:
        return np.asarray(x, dtype=float).reshape(1, -1)
    except (TypeError, ValueError) as e:
        raise ValueError(f"(mrDispOverlay) range and clip take numbers [min max], not {x!r}") \
            from e


#: mrTools' colormaps of numGrays grays followed by numColors colours (redGreenCmap(numGrays,
#: numColors), ...): a name given to mr_disp_overlay is made with 0 grays and 256 colours --
#: viewSet 'overlayCmap''s name(256) gives 256 grays and the 96 colours after them, a mostly
#: grey overlay (and fails for bicolorCmap and rygbCmap, which need numColors)
_GRAYS_THEN_COLOURS = ("bicolorCmap", "cmapExtendedHSV", "coolCmap", "hsvDoubleCmap",
                       "overlapCmap", "redGreenCmap", "rygbCmap")


def _colormap(x):
    """A colormap option's value: an n x 3 array; a name (port only) is viewSet 'overlayCmap''s
    ``name(256)`` (core/colormaps.py eval_colormap) -- mrTools' grays-then-colours colormaps
    (:data:`_GRAYS_THEN_COLOURS`) made with 0 grays and 256 colours."""
    if isinstance(x, str):
        from ..core.colormaps import COLORMAP_FUNCTIONS, eval_colormap
        try:
            if x in _GRAYS_THEN_COLOURS:
                return np.asarray(COLORMAP_FUNCTIONS[x](0, 256), dtype=float)
            return np.asarray(eval_colormap(x, 256), dtype=float)
        except NotImplementedError as e:
            raise ValueError(f"(mrDispOverlay) cmap {x!r}: {e} -- give an n x 3 array, or a "
                             "colormap's name: hot, jet, gray, cool, hsv, ..., mrTools' "
                             "redGreenCmap, ...") from e
    try:
        return np.asarray(x, dtype=float)
    except (TypeError, ValueError) as e:
        raise ValueError(f"(mrDispOverlay) cmap takes an n x 3 array of colours (or a "
                         f"colormap's name), not {x!r}") from e


def _text(x) -> str:
    """A name option's value as text (a number by num2str: MATLAB fails on it)."""
    if isinstance(x, str):
        return x
    if isinstance(x, np.ndarray) and x.dtype.kind in "US":
        return "".join(str(c) for c in np.ravel(x))
    if _is_number(x):
        return num2str(float(np.ravel(np.asarray(x, dtype=float))[0]))
    return str(x)


def _names(x) -> list:
    """overlayNames as a list of names (one text: a list of that name -- MATLAB's overlayNames{1}
    fails on a text; a numpy array of texts: its texts)."""
    if isinstance(x, str):
        return [x]
    if isinstance(x, np.ndarray) and x.dtype == object:
        return [_text(e) for e in x.ravel(order="F")]
    if _texts_array(x):
        return [str(e) for e in x.ravel(order="F")]
    if isinstance(x, (list, tuple)):
        return [_text(e) for e in x]
    return [_text(x)]


def _maps(overlay) -> list:
    """cellArray(overlay): a list (or a cell) of maps, or one map -- each copied once (MATLAB's
    value semantics: the script's array changed afterwards does not change the overlay; a nested
    list becomes an array); None among them is MATLAB's [] (an empty map). None or an empty list
    as the whole: no maps (MATLAB's {} -- the form that installs only ``d``)."""
    if overlay is None:
        return []
    if isinstance(overlay, (list, tuple)):
        items = list(overlay)
    elif isinstance(overlay, np.ndarray) and overlay.dtype == object:
        items = list(overlay.ravel(order="F"))
    else:
        items = [overlay]
    return [np.zeros((0, 0)) if m is None else np.array(m) for m in items]


def _scans(scan_num) -> list:
    if scan_num is None or is_empty(scan_num):
        return []
    try:
        return [int(round(float(s))) for s in np.ravel(np.asarray(scan_num, dtype=float))]
    except (TypeError, ValueError) as e:
        raise ValueError(f"(mrDispOverlay) scan_num takes scan numbers, not {scan_num!r}") from e


def _check_view(v):
    """The view passed in: a live View (a view number is taken as MATLAB's viewGet takes it);
    anything else refused."""
    if isinstance(v, str):
        raise TypeError(f"(mrDispOverlay) v must be a view or None, not the text {v!r}: the "
                        "options follow the view -- pass None for it (MATLAB's [])")
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        n = int(v)
        w = mlr.views[n - 1] if 1 <= n <= len(mlr.views) else None
        if w is None:
            raise ValueError(f"(mrDispOverlay) There is no view {n}")
        return w
    if not isinstance(v, View):
        raise TypeError(f"(mrDispOverlay) v must be a view (new_view(), get_mlr_view()) or None, "
                        f"not {type(v).__name__}")
    n = v.view_num
    if not (1 <= n <= len(mlr.views)) or mlr.views[n - 1] is not v:
        raise ValueError("(mrDispOverlay) The view passed in no longer exists (deleted, its "
                         "window closed, or its session closed)")
    return v


def _session_open():
    """MATLAB's mrGlobals before a call without a view: the session open in this process, else
    the current folder's, opened here (read-only again when it closed read-only earlier in the
    process: core/mlr.py open_session) -- RuntimeError, before anything is opened or installed,
    when there is neither."""
    if not mlr.is_open:
        mr_globals()
    if not mlr.is_open:
        raise RuntimeError("(mrDispOverlay) No session is open, and the current folder "
                           f"({os.getcwd()}) holds no mrSession.mat: open one first -- "
                           "open_session(<session folder>) -- or work in the session's folder")


def _min_max(maps):
    """MATLAB's ``min(minOverlay, min(overlay{i}(:)))`` over the maps (NaN ignored; an empty map
    left out)."""
    lo, hi = np.inf, -np.inf
    for a in maps:
        if a.size == 0:
            continue
        if a.dtype.kind not in "biufc":
            raise ValueError(f"(mrDispOverlay) A map holds no numbers (a numpy array of "
                             f"dtype {a.dtype}): give arrays of the scan's dimensions")
        a = a.astype(float) if a.dtype.kind in "biu" else a
        finite = ~np.isnan(a) if a.dtype.kind in "fc" else np.ones(a.shape, dtype=bool)
        if np.any(finite):
            lo = float(np.fmin(lo, np.nanmin(a)))
            hi = float(np.fmax(hi, np.nanmax(a)))
    return lo, hi


def _help_text() -> str:
    return inspect.cleandoc(mr_disp_overlay.__doc__ or "")


# ----------------------------------------------------------------------------------------------
# mrDispOverlay
# ----------------------------------------------------------------------------------------------
def mr_disp_overlay(overlay=UNSET, scan_num=UNSET, group_num=UNSET, v=None, *args, show=None,
                    block=None, fix_interrogator=False, **options):
    """v, analysis = mr_disp_overlay(overlay, scan_num, group_num, v=None, *options, **keywords)

    Show maps computed in a script as overlays in the mrLoadRet window, fully interrogable --
    the port of mrTools' mrDispOverlay (mrLoadRet/Analysis/QuickAnalysis/mrDispOverlay.m,
    Justin Gardner, 04/04/07).

        MATLAB:  [v analysis] = mrDispOverlay(overlay, scanNum, groupNum|analysis, <v>,
                                              <options>)
        Python:  v, analysis = mr_disp_overlay(overlay, scan_num, group_num, v=None,
                                               *options, show=None, block=None,
                                               fix_interrogator=False, **keywords)

    ``mrDispOverlay`` is the same function under MATLAB's name (``from
    mrpytools.analysis.dispoverlay import mrDispOverlay``). The arguments are MATLAB's, in
    MATLAB's order, with MATLAB's 1-based scan and group numbers; ``None`` is MATLAB's ``[]``.
    The options can be given as MATLAB's option strings (``'overlayName=myMap'``, ``'range',
    [0, 1]``) after the view, or as keywords (``overlayName='myMap'``, ``range=[0, 1]``; the
    snake_case names overlay_name, overlay_names, colormap_type, anal_name and save_name too),
    or both. Called with fewer than three arguments, the function prints this help and returns
    ``(None, None)`` (MATLAB: ``help mrDispOverlay``).

    A user guide, organised by task, shows the whole workflow with maps computed from a session's
    time series -- temporal SNR, the correlation with the stimulus model, a difference between
    conditions --, the terminal command and what to do when something goes wrong:
    docs/mr_disp_overlay.md in the repository.

    Quick start
    -----------
    In IPython (in the venv: ``pip install ipython`` once, then ``ipython``)::

        import numpy as np
        from mrpytools.core.mlr import open_session
        from mrpytools.core.view import new_view, view_get
        from mrpytools.analysis.dispoverlay import mr_disp_overlay, get_mlr_view

        open_session("~/data/mysession", read_only=True)   # (MATLAB: cd there) -- nothing written
        v = new_view()
        dims = view_get(v, "scanDims", 1, 2)           # scan 1 of group 2: [x y z]
        m = np.random.rand(*[int(d) for d in np.ravel(dims)])
        mr_disp_overlay(m, 1, 2)                       # the mrLoadRet window opens with m
        mr_disp_overlay(-m, 1, 2, get_mlr_view(), overlayName="minus")   # into that window

    The prompt comes back at once and the window stays live, as MATLAB's (IPython's Qt event
    loop -- ``%gui qt`` -- is turned on by the first call if no event loop runs; Jupyter the
    same). ``read_only=True``: closing the window writes nothing, not even mrLastView.mat; leave
    it out only for a session of your own that may change. The guide: docs/mr_disp_overlay.md.

    In a plain script (``python myscript.py``) each call that opens the window waits until it is
    closed, as matplotlib's ``show()`` does -- so a script shows its maps in one call::

        mr_disp_overlay([m, -m], 1, 2, overlayNames=["plus", "minus"])   # waits

    or makes its calls with ``block=False`` and waits at the end (:func:`wait_for_windows`)::

        mr_disp_overlay(m, 1, 2, block=False)
        mr_disp_overlay(-m, 1, 2, get_mlr_view(), overlayName="minus")
        wait_for_windows()                             # until the window is closed

    Where the overlays go -- the window
    ------------------------------------
    * **No view given** (``v`` None, MATLAB's ``[]``), **no save name**: the mrLoadRet window
      opens -- MATLAB's ``v = mrLoadRet`` --, the overlays are installed into its view and shown
      (the window's group and scan set to ``group_num`` and the first scan). The window opens on
      the session open in this process (``open_session``; when none is open, on the current
      folder's, as MATLAB's mrLoadRet does) and restores mrLastView.mat as ``mrpytools gui``
      does: so, as in MATLAB, when that file loads an analysis in the group, the overlays go
      *into that analysis* (the group's current one); otherwise into a new analysis
      'mrDispOverlayAnal' (``analName``). Each call without a view opens **another** window,
      as MATLAB's mrLoadRet does (each restoring mrLastView.mat); to add to an open window pass
      its view: ``get_mlr_view()``.
    * **A view of a window** (``get_mlr_view()``, or the ``v`` an earlier call returned while
      its window is open): the overlays go into that view, and that window is redrawn and set to
      the group and scan (MATLAB's ``fignum`` branch).
    * **A view without a window** (``new_view()``): the overlays go into it, nothing is shown;
      the view is set to the group and the first scan; it is returned.
    * **A save name** (``saveName``) **and no view**: a new view, the analysis saved, the view
      deleted -- nothing is shown (MATLAB's own rule). The session stays open (MATLAB's
      deleteView of the last view clears MLR, which its next call reloads from the current
      folder: a Python script opens its session by path).
    * ``show=False`` and no view: the same without the save -- a new view, deleted at the end;
      ``analysis`` is what was installed. This is MATLAB's ``[v analysis] =
      mrDispOverlay(...)`` with two outputs (MATLAB's ``nargout >= 2`` shows nothing), which
      Python cannot tell from ``v, analysis = ...``: a Python call always gets both values, so
      without ``show=False`` it opens the window.
    * ``show=True`` with a save name (and no view): first exactly MATLAB's saveName call -- a
      new view, the analysis saved, the view deleted --, then the window opens and the overlays
      are installed there as without a save name (an analysis the window restores keeps its
      name); ``analysis`` is the window's. ``show=True`` with a view that has no window is
      refused.

    Every refusal is decided before anything is opened or installed (a group or scan the
    session lacks, an analysis passed in whose group it lacks, ``params`` that is no struct,
    ``d`` with several scans, a colormap name not known, a malformed option string, a save name
    while the session is read-only): the window does not open then. A call without a view when
    no session is open opens the current folder's (MATLAB's mrGlobals) -- or is refused at once
    when there is none.

    Whether the call waits for the window (``block``)
    ------------------------------------------------
    * **IPython with Qt's event loop** (``%gui qt``, ``%matplotlib qt``): the call returns at
      once; the window stays live while the prompt waits (MATLAB's behaviour). IPython is not
      in the venv by default: ``pip install ipython`` there.
    * **IPython without an event loop**: the call turns Qt's on (what ``%gui qt`` does, with a
      line saying so) and returns.
    * **IPython with another toolkit's loop** -- 'osx', which pyplot turns on with matplotlib's
      default macosx backend on a Mac, or ``%gui tk`` ...: IPython refuses ``%gui qt`` while it
      runs, so the call waits as in a script, with a line saying so. For a live window and
      prompt: ``%matplotlib qt`` before plotting, or ``%gui`` (no argument: turns that loop off)
      then ``%gui qt``.
    * **Jupyter** (ipykernel): ``%gui qt`` first (the call turns it on too); a cell does not run
      inside Qt's loop -- ipykernel leaves it when a message arrives and runs it again between
      cells --, so the call returns and the window runs beside the notebook. (ipykernel 7.0.0
      and 7.0.1 broke GUI event loops -- a window that does not respond --; 7.1.0 fixed them.)
    * **A plain script**, ``python -c``, the plain ``python`` prompt, ``ipython script.py``
      without ``-i``: the call shows the window and waits until it is closed (Qt's event loop
      runs meanwhile); Ctrl-C in the terminal closes the window (File > Quit) and raises
      KeyboardInterrupt; Ctrl-C again stops waiting at once -- except while a modal dialog is
      open, whose own event loop runs until it is answered (the wait ends then).
    * **Inside the mrLoadRet program** (a plugin, an analysis or an interrogator calling it,
      while Qt's event loop runs): never waits, never starts a second event loop; a call
      without a view opens another window, as MATLAB's.
    * ``block=True`` waits -- also after a call into a window's view --, ``block=False``
      returns at once, whatever the above says (except inside a running event loop, which never
      waits). Several calls in a script: ``block=False``, then :func:`wait_for_windows`. Tests
      use ``block=False``.

    **Closing the last window** (or File > Quit, which closes them all) is mrQuit for the
    session: mrLastView.mat is saved (unless the session is read-only) and the session is closed
    -- the views a script made on it are gone too; after a call that waited, the returned view
    is None. (Closing one of several windows closes only it, nothing saved; MATLAB's close
    button quits them all.) Open the session again yourself before a later call --
    ``open_session(folder, read_only=True)``, then ``v = new_view()``: a call with no session
    open takes the current folder's (MATLAB's mrGlobals) -- read-only once a session was open
    read-only in the process (core/mlr.py mr_globals) --, so start IPython or a script outside
    session folders. A
    session open read-only (``open_session(folder, read_only=True)``, or ``mlr.read_only =
    True`` after ``open_session``) gives a read-only window (nothing written, mrLastView.mat not
    saved; ``mrpytools gui --read-only``'s behaviour) -- and stays read-only: its folder is
    remembered when it closes and opened read-only again by every later call of the process (a
    warning says so), until ``open_session(folder, read_only=False)``. **Without PySide6** (the
    'gui' extra), or on Linux without a display (no DISPLAY / WAYLAND_DISPLAY: Qt would end the
    process), the window cannot open: a warning says so, and the overlays go into a new view
    without a window, which is returned (with the analysis), as a script can then save or
    render it. A call that would open, redraw or wait for a window from a thread other than the
    main one is refused (Qt's windows live in the main thread).

    getMLRView: ``get_mlr_view()`` returns the open window's view (the last one opened when
    there are several, with MATLAB's line '(getView) Multiple figures open, returning last
    one'), None when no window is open.

    Arguments
    ---------
    overlay
        One map -- an array of the scan's dimensions (``view_get(v, 'scanDims', scan, group)``:
        x, y, slices) -- or a list (or a MATLAB cell) of maps. Several maps with one scan:
        several overlays of that scan. Several scans: a map per scan, in the order of the scans
        (one overlay with data for each), or one map for all of them (with MATLAB's line
        '(mrDispOverlay) Only 1 overlay passed in. Installing that overlay for scan N' for each
        scan after the first). Each map is copied (MATLAB's value semantics: changing the array
        afterwards does not change the overlay). ``None`` or ``[]``: no maps (MATLAB's ``{}``)
        -- the form that installs only ``d``, into the current analysis or a new one (MATLAB
        fails on it at mrDispOverlay.m:197 unless overlayNames is given -- its overlayNames is
        never set when there are no maps --; with overlayNames it installs ``d`` into the
        current analysis, and into a new analysis fails at dateString, :294). A map whose size
        is not the scan's is not installed (viewSet newOverlay's warning 'Incorrect data array
        size...').
    scan_num
        A scan number, or a list of them, of the group.
    group_num
        A group number or name -- or an **analysis struct** (an erAnal loaded with
        ``load_analysis_file``, or what an earlier call returned): it is installed in its group
        (viewSet newAnalysis: one of the same name is replaced) and the overlays go into it
        (MATLAB's ``mrDispOverlay(map, 1, erAnal)``).
    v
        None (MATLAB's ``[]``: see "Where the overlays go"), a view without a window
        (``new_view()``), or a window's view (``get_mlr_view()``). A view number is taken too.
        Options given as strings follow it: pass None to give them without a view.

    Options (MATLAB's names; option strings or keywords)
    -----------------------------------------------------
    An option given an empty value (``'range', []``, ``saveName=''``) is not given (MATLAB's
    ieNotDefined), and its default is used.

    overlayName
        The overlay's name, made a valid MATLAB name (fixBadChars: 'my map' becomes 'my_map').
        Default 'mrDispOverlay', or the first of ``overlayNames``. Several maps for one scan
        without ``overlayNames``: <overlayName>1, <overlayName>2, ...
    overlayNames
        A name per overlay (several maps for one scan): a list (or a cell, or a numpy array of
        texts); fewer names than maps: the missing ones are <overlayName>n (overlayName being
        the first name made a valid name when it is not given: {'first'} for two maps gives
        'first', 'first2'). The names are used as given (no fixBadChars). One overlay (one map,
        or several scans) is named ``overlayName``.
    cmap
        The colormap: an n x 3 array (default: the brightest 256 colours of hot(312) -- MATLAB's
        "a little bit less on the dark end"); a list of them, one per overlay (the missing ones
        the first's). Port only: a colormap name ('jet', 'gray', 'hot', mrTools' 'redGreenCmap',
        ...), evaluated as viewSet 'overlayCmap' does (``name(256)``) -- except mrTools'
        colormaps of grays then colours (redGreenCmap, coolCmap, hsvDoubleCmap, overlapCmap,
        cmapExtendedHSV, bicolorCmap, rygbCmap), made with 0 grays and 256 colours (``name(256)``
        would give 256 grays and 96 colours after them); a name not known is refused.
    colormapType
        'setRangeToMax' (default), 'normal', 'setRangeToMaxAroundZero', ...; a list (or a numpy
        array of texts), one per overlay.
    range
        The colormap's range [min max] (default: the smallest and largest value of all the
        maps, NaN ignored); a list of pairs, one per overlay (the missing ones the first's).
        ``range=[0, 1]`` is one range; ``range=[[0, 1], [-1, 1]]`` two.
    clip
        The values shown [min max] (default as range; clip [0.1 -0.1] -- min above max -- hides
        the values between -0.1 and 0.1); one per overlay as range.
    interrogator
        The function a click on the overlay runs (default 'timecoursePlot'). Into an analysis
        passed in: still 'timecoursePlot', not that analysis' overlay's of the same name --
        MATLAB's quirk, kept (``fix_interrogator=True`` takes that overlay's).
    analName
        The name and type of the new analysis (default 'mrDispOverlayAnal'; its folder in the
        group's: ``<group>/<analName>/``). Not used when the overlays go into an existing
        analysis.
    d
        Any value, installed as the analysis' ``d`` for the scan (one scan only): a new
        analysis' ``d{scan}``, or viewSet newd into the current analysis -- with no maps
        (``overlay`` None), the way to put a d structure into an analysis. Installed as given,
        not copied (as view_set newd does): the analysis holds that object.
    params
        A struct (or dict) copied into each overlay's params, whose scanNum is then set to the
        overlay's scans. MATLAB's ``'params.x', x`` (also ``'params.x=3'``) sets one field.
    saveName
        Save the analysis as ``<session>/<group>/<analysis type>/<saveName>.mat`` (viewSet
        analysisName, saveAnalysis, with its line 'Saving <file>...done' -- the analysis is
        renamed saveName, also the current analysis the overlays went into; an existing file:
        the overwritePolicy preference, as saveAnalysis). Without a view nothing is shown (see
        above).

    Port-only keywords: ``show`` (None: MATLAB's rule; False: never open the window -- MATLAB's
    two outputs --; True: open it, also with a save name), ``block`` (None: decided as above;
    True / False: wait / do not wait for the window), ``fix_interrogator`` (above). A keyword
    that is no option raises TypeError; an option string naming something else is ignored with
    a line saying so (MATLAB's evalargs sets such a variable without a word -- for 'v',
    'overlay', 'scanNum' or 'groupNum' that changes MATLAB's call).

    MATLAB's option strings (evalargs)
    -----------------------------------
    ``'name=value'``: a value that reads as a number is that number (``'range=[0 1]'``,
    ``'clip=-1'``), one in quotes is evaluated (``"overlayName='my map'"``), anything else is
    the text (``'overlayName=r2'``). ``'name', value``: the next argument whatever it is (a
    text too); a name last alone is 1. Arguments that are no text are skipped. The last
    assignment of a name counts (``'colormapType','normal','colormapType=setRangeToMax'`` gives
    'setRangeToMax'); keywords come after the strings. ``'params.x', 3`` sets params.x.
    (MATLAB evaluates the text after the '=' as code: ``'clip=0.1 -0.1'`` is 0 there and
    ``'range=-1 1'`` a syntax error, where the port reads the two numbers; write
    ``'clip=[0.1 -0.1]'`` for both.)

    What is installed
    -----------------
    Each overlay: name, function '', groupName, reconcileFunction 'defaultReconcileParams',
    data (a cell with a map for each of its scans, [] for the others), params (``params``'
    fields and scanNum), date, range, clip, colormap, alpha 1, colormapType, interrogator --
    then viewSet newOverlay's checks, defaults (colorRange, mergeFunction) and reconcile (the
    params' tseriesFile). When the view's group has no current analysis, a new one (MATLAB's
    "bogus analysis"): name and type ``analName``, groupName, function '', guiFunction '',
    params.scanNum (the scans given), reconcileFunction 'defaultReconcileParams', the overlays,
    curOverlay 1, date, d{scan} = ``d`` -- installed with viewSet newAnalysis (which replaces an
    analysis of that name). Otherwise the overlays join the current analysis (viewSet
    newOverlay: one of the same name is replaced, or merged when its params are the same) and
    ``d`` goes in with viewSet newd. The view (or window) ends on ``group_num`` and the first
    scan.

    Returns
    -------
    ``(v, analysis)``: ``v`` the view the overlays went into -- the window's (while it is open:
    None when the call waited until it was closed), the one passed in, or the new view kept
    when the window could not open --, None when the view was made here and deleted (a save
    name, ``show=False``; MATLAB's deleteView empties the caller's ``v`` too); ``analysis`` the
    view's current analysis afterwards (MATLAB returns it with two outputs) -- the view's own
    struct, not a copy (the port's view_get returns what the view holds: changing it changes
    the view's analysis; ``analysis.copy(deep=True)`` for one of your own) --, None when nothing
    was installed ('Only N overlays found for M scans').

    Examples (MATLAB's help, translated)
    ------------------------------------
    A map for scan 1 of group 2, shown in the window::

        mr_disp_overlay(m, 1, 2)                     # mrDispOverlay(map,1,2)

    Maps for several scans (a list of maps, one per scan), or one map for all::

        mr_disp_overlay([m1, m2], [1, 2], 2)         # mrDispOverlay(map,[1 2],2)
        mr_disp_overlay(m, [1, 2], 2)

    Several maps for one scan, named::

        mr_disp_overlay([m1, m2], 1, 2, None, "overlayNames", ["map1name", "map2name"])
        mr_disp_overlay([m1, m2], 1, 2, overlayNames=["map1name", "map2name"])   # the same

    Into an existing analysis (an erAnal) instead of a group::

        import os
        from mrpytools.core.mlr import mlr
        from mrpytools.io.session import load_analysis_file
        er_anal = load_analysis_file(os.path.join(mlr.home_dir, "Concatenation", "erAnal",
                                                  "erAnal.mat"))
        mr_disp_overlay(m, 1, er_anal)               # mrDispOverlay(map,1,erAnal)
        mr_disp_overlay(m, 1, er_anal, None, "overlayName=myMap")

    Into the window that is open (MATLAB: getMLRView)::

        mr_disp_overlay(m, 1, 2, get_mlr_view(), overlayName="second")

    Save an analysis without viewing anything::

        v = new_view()
        m = np.random.rand(*[int(d) for d in np.ravel(view_get(v, "scanDims"))])
        mr_disp_overlay(m, 1, 1, None, "overlayName=rand", "saveName=randAnalysis")
        # -> <session>/<group 1>/mrDispOverlayAnal/randAnalysis.mat

    The analysis without showing or saving it (MATLAB's two outputs)::

        _, analysis = mr_disp_overlay(m, 1, 2, show=False)

    The image of the overlay on an anatomy (MATLAB: refreshMLRDisplay's img)::

        from mrpytools.io.anat import load_anat
        from mrpytools.render.display import refresh_display
        v = new_view()
        load_anat(v, "jg_left_occipital.hdr")        # v = loadAnat(v,'jg_left_occipital.hdr')
        m = np.random.rand(*[int(d) for d in np.ravel(view_get(v, "scanDims", 1, 3))])
        v, _ = mr_disp_overlay(m, 1, 3, v)           # v = mrDispOverlay(map,1,3,v)
        img = refresh_display(v).img                 # rows x columns x RGB

    Options as MATLAB's strings, or keywords::

        mr_disp_overlay(m, 1, er_anal, None, "overlayName=myMap", "cmap", jet_map,
                        "colormapType=setRangeToMaxAroundZero", "range", [-1, 1],
                        "clip", [0.1, -0.1], "interrogator=eventRelatedPlot",
                        "params.threshold", 0.05)
        mr_disp_overlay(m, 1, 2, overlayName="myMap", range=[-1, 1], clip=[0.1, -0.1],
                        colormapType="setRangeToMaxAroundZero", params={"threshold": 0.05})

    A d structure into the current analysis, without maps::

        mr_disp_overlay(None, 1, 2, get_mlr_view(), d=my_d)

    The terminal command ``mrpytools disp-overlay <session> <map.nii> ...`` does the same for
    NIfTI maps made by other programs (``mrpytools disp-overlay --help``).

    Messages
    --------
    MATLAB's: '(mrDispOverlay) Num overlays: N', the two 'Only ...' lines above, viewSet's
    ('(viewSet:newOverlay) Installing overlays for <analysis>', its warnings), saveAnalysis'
    'Saving <file>...done'. They go through ``mlr.disp`` / ``mlr.warn``. In a script without a
    window the informational lines go only to the package's log, which shows nothing until it
    is set up -- ``configure_logging(log_file=None)`` (core/ui.py) prints them in the terminal
    --; warnings are printed (Python's warnings). While a window is open the informational
    lines go to the terminal (stderr) and to the log file when one is set up (``mrpytools
    gui``, ``mrpytools disp-overlay``), warnings also to the window's status bar.

    Differences from MATLAB (docs/differences.md, "mrDispOverlay in the window (2026-12-07)"
    and "Concatenate: projectOutMeanVector")
    -----------------------------------------------------------------------------------
    * Python has no nargout: ``show=False`` is MATLAB's two outputs (above). A call waits for
      its window only where nothing else keeps it live (a script: above).
    * The window opens on the session open in the process, wherever the current folder is
      (MATLAB's mrLoadRet needs the current folder to hold mrSession.mat and refuses another
      session's); the current folder's session only when none is open.
    * Every refusal comes before anything is opened or installed (MATLAB opens mrLoadRet, and
      installs an analysis passed in, before it fails). The view a call makes and deletes (a
      save name, ``show=False``) leaves the session open (MATLAB's deleteView of the last view
      clears MLR).
    * A group given by name works throughout (MATLAB's ends with viewSet(v,'curGroup',
      groupNum(1)) -- the name's first letter -- and fails there, after installing and
      saving). A scan that the group does not have is refused (MATLAB: no error -- viewSet
      newOverlay warns 'Incorrect number of scans' and installs no overlay, viewSet curScan
      prints 'Scan 5 out of range [1:3]'); a text where the view goes, a view that no longer
      exists, ``params`` that is no struct: refused.
    * Into an analysis without an overlays field: 'timecoursePlot' (MATLAB: interrogator
      undefined, an error after the analysis is installed). No maps (``overlay`` None): ``d``
      installed into the current analysis or a new one (MATLAB fails at mrDispOverlay.m:197
      unless overlayNames is given; with it, a new analysis fails at dateString, :294).
      ``d`` with several scans: refused (MATLAB: d{scanNum} = d fails). overlayNames as one
      text: one name (MATLAB: overlayNames{1} fails); as a numpy array of texts: its names. An
      analName that is no MATLAB name: used as given (MATLAB's a.(analName) fails).
    * A view made here is deleted also when the call stops half-way (MATLAB leaves it in MLR:
      an error, or 'Only N overlays found for M scans'); 'Only N overlays ...' returns
      ``(v or None, None)`` (MATLAB with two outputs: 'Output argument analysis not
      assigned').
    * An empty map is left out of the default range (MATLAB's min of [] makes range and clip
      []). ``cmap`` may be a colormap's name. A numeric overlayName becomes its num2str text
      (MATLAB's fixBadChars fails on a number). Option strings' values are read, not evaluated
      (above).
    * The printout: viewSet's '(viewSet:newOverlay) Installing overlays for ...' without
      disppercent's timing; the port's line for an ignored option string.
    """
    if overlay is UNSET or scan_num is UNSET or group_num is UNSET:
        print(_help_text())
        return None, None
    opts = _options(args, options)
    save_name = opts.get("saveName")
    if v is not None:
        v = _check_view(v)
    mode = display_mode(v, save_name, show)
    if mode == REFRESH:
        _main_thread("redraw")
    if v is None:
        _session_open()
    plan = _plan(v, overlay, scan_num, group_num, opts, fix_interrogator)
    if save_name is not None:                 # (a read-only session: refused before anything)
        check_writable(what=f"Analysis {_text(save_name)}")
    backend = window = None
    if mode == WINDOW:
        backend = _gui_backend()
        if backend is None:
            mode = KEPT
        else:
            _main_thread("open")
    if mode == WINDOW and save_name is not None:
        # show=True with a save name: MATLAB's saveName call first (a view made, saved, deleted)
        # -- not the window's analysis renamed --, then the window without the save
        _in_temporary_view(plan, save_name)
        save_name = None
    if mode == WINDOW:
        window = backend.open_window()
        v = window.v
    elif mode in (TEMPORARY, KEPT):
        v = new_view()
        if v is None:
            raise RuntimeError("(mrDispOverlay) No session open: cannot make a view (open one "
                               "first: open_session(<folder>), or work in the session's folder)")
    if mode == TEMPORARY:
        return None, _in_temporary_view(plan, save_name, v)
    try:
        analysis = _apply(v, plan, save_name, viewing=mode in (WINDOW, REFRESH))
    except BaseException:
        if mode == KEPT:
            _delete_quietly(v)
        raise
    if mode == REFRESH and block is True:
        backend = _gui_backend(quiet=True)
    if backend is not None and mode in (WINDOW, REFRESH):
        if _after_install(backend, block, opened=mode == WINDOW):
            v = None                      # (the call waited: the window closed, the session too)
    return v, analysis


def _in_temporary_view(plan, save_name, v=None):
    """The install in a view made for it (``v``; a new one when None), deleted afterwards --
    also when the call stops half-way -- without closing the session (core/view.py delete_view's
    keep_session). Returns the analysis installed."""
    if v is None:
        v = new_view()
        if v is None:
            raise RuntimeError("(mrDispOverlay) No session open: cannot make a view")
    try:
        analysis = _apply(v, plan, save_name, viewing=False)
    except BaseException:
        _delete_quietly(v)
        raise
    delete_view(v, keep_session=True)
    return analysis


def _delete_quietly(v):
    """Delete a view this call made, when it stops half-way (it may be gone already); the
    session stays open."""
    try:
        n = v.view_num
        if 1 <= n <= len(mlr.views) and mlr.views[n - 1] is v:
            delete_view(v, keep_session=True)
    except Exception:  # noqa: BLE001  (the original error is the one to see)
        pass


class _Plan:
    """What a call installs, worked out from the arguments and the session -- every refusal of
    the call decided -- before anything is opened or installed (:func:`_plan`)."""

    __slots__ = ("anal", "group", "group_name", "n_scans", "scans", "maps", "overlay_name",
                 "overlay_names", "n_overlays", "ranges", "clips", "cmaps", "types",
                 "interrogator", "anal_name", "extra", "has_d", "d")


def _group_number(v, group_num):
    """The group of a call -- a number, a name, or an analysis struct's groupName -- as a
    number of the session; ``(group, analysis struct or None)``. Refused (ValueError; a number
    out of range MatlabError, viewSet curGroup's text) when the session has no such group."""
    anal = None
    if isinstance(group_num, dict) and not isinstance(group_num, MatStruct):
        group_num = MatStruct(dict(group_num))
    if isinstance(group_num, MatStruct):                     # an analysis struct was passed
        anal = group_num
        name = anal.get("groupName") if "groupName" in anal else None
        g = view_get(v, "groupNum", name) if isinstance(name, str) else None
        if is_empty(g):
            raise ValueError(f"(mrDispOverlay) The analysis passed in has no group of this "
                             f"session (groupName {name!r})")
        return int(round(float(np.ravel(np.asarray(g, dtype=float))[0]))), anal
    if isinstance(group_num, str):
        g = view_get(v, "groupNum", group_num)
        if is_empty(g):
            raise ValueError(f"(mrDispOverlay) No group {group_num}")
        return int(round(float(np.ravel(np.asarray(g, dtype=float))[0]))), None
    if group_num is None or is_empty(group_num):
        raise ValueError("(mrDispOverlay) No group given (MATLAB's viewSet curGroup fails)")
    try:
        raw = float(np.ravel(np.asarray(group_num, dtype=float))[0])
    except (TypeError, ValueError) as e:
        raise ValueError(f"(mrDispOverlay) group_num takes a group number or name, or an "
                         f"analysis struct, not {group_num!r}") from e
    n_groups = int(view_get(v, "nGroups") or 0)
    group = int(round(raw))
    if not 1 <= group <= n_groups:
        shown = group if raw == group else raw
        raise MatlabError(f"(viewSet) groupNum {shown} out of range: [1 {n_groups}]")
    return group, anal


def _plan(v, overlay, scan_num, group_num, opts, fix_interrogator) -> _Plan:
    """mrDispOverlay.m:108-218 without installing anything: the group, the scans, the maps
    (copied) and the options worked out for :func:`_apply`, and every refusal of the call --
    the group and the scans against the session (``v`` a view on it, or None: the session
    open), an analysis' group, params no struct, d with several scans, the option values that
    cannot be used (a colormap name not known, a range that is no numbers) -- raised here, so
    that nothing is opened or installed when the call is refused."""
    p = _Plan()
    opt = opts.get
    p.group, p.anal = _group_number(v, group_num)
    p.scans = _scans(scan_num)
    if not p.scans:
        raise ValueError("(mrDispOverlay) No scan given (MATLAB's scanNum(1) fails)")
    p.group_name = view_get(v, "groupName", p.group)
    p.n_scans = int(view_get(v, "nScans", p.group) or 0)
    bad = [s for s in p.scans if not 1 <= s <= p.n_scans]
    if bad:
        raise ValueError(f"(mrDispOverlay) Scan {bad[0]} out of range [1:{p.n_scans}] of group "
                         f"{p.group_name}: nothing installed")
    p.maps = _maps(overlay)
    lo, hi = _min_max(p.maps)

    cmap = opt("cmap")
    if cmap is None:
        cmap = hot(312)[-256:]                    # a little bit less on the dark end
    colormap_type = opt("colormapType", "setRangeToMax")
    rng = opt("range", [lo, hi])
    clip = opt("clip", [lo, hi])
    p.anal_name = _text(opt("analName", "mrDispOverlayAnal"))
    overlay_names = opt("overlayNames")
    overlay_names = None if overlay_names is None else _names(overlay_names)
    overlay_name = opt("overlayName")
    if overlay_name is None:
        overlay_name = "mrDispOverlay" if not overlay_names else overlay_names[0]
    p.overlay_name = fix_bad_chars(_text(overlay_name))

    interrogator = opt("interrogator")
    if interrogator is None:
        # mrDispOverlay.m:163-179: never sets interrogatorFound, so an analysis passed in gives
        # 'timecoursePlot' too (kept); fix_interrogator: its overlay of that name's interrogator.
        # (An analysis without an overlays field leaves MATLAB's interrogator undefined.)
        interrogator = "timecoursePlot"
        anal = p.anal
        if anal is not None and fix_interrogator and "overlays" in anal \
                and not is_empty(anal.overlays):
            for o in anal.overlays:
                if str(o.get("name")) == p.overlay_name and not is_empty(o.get("interrogator")):
                    interrogator = o.interrogator
    elif not isinstance(interrogator, str):
        interrogator = _text(interrogator)
    p.interrogator = interrogator

    p.ranges = [_pair(x) for x in _cell_array(rng, "pair")]
    p.clips = [_pair(x) for x in _cell_array(clip, "pair")]
    p.cmaps = [_colormap(x) for x in _cell_array(cmap, "map")]
    p.types = [_text(x) for x in _cell_array(colormap_type, "text")]
    if len(p.scans) == 1:
        p.n_overlays = len(p.maps)
        if overlay_names is None:
            overlay_names = [f"{p.overlay_name}{i}" for i in range(1, p.n_overlays + 1)]
        overlay_names = list(overlay_names) + [f"{p.overlay_name}{i}"
                                               for i in range(len(overlay_names) + 1,
                                                              p.n_overlays + 1)]
        for lst in (p.ranges, p.clips, p.cmaps, p.types):
            if lst:
                lst.extend(lst[0] for _ in range(len(lst), p.n_overlays))
    else:
        p.n_overlays = 1
    for lst in (p.ranges, p.clips, p.cmaps, p.types):
        if len(lst) < p.n_overlays:
            raise ValueError("(mrDispOverlay) range, clip, cmap and colormapType need a value "
                             "(an empty list gives none)")
    p.overlay_names = overlay_names

    extra = opt("params")
    if extra is not None and not isinstance(extra, (MatStruct, dict)):
        raise TypeError("(mrDispOverlay) params must be a struct (or dict): MATLAB's "
                        "o.params.scanNum = [] fails on anything else")
    p.extra = extra
    p.has_d = "d" in opts
    if p.has_d and len(p.scans) != 1:
        raise ValueError("(mrDispOverlay) 'd' can be installed for one scan only (MATLAB's "
                         "d{scanNum} = d, or viewSet newd, fails for several)")
    p.d = opt("d")
    return p


def _apply(v, p, save_name, *, viewing):
    """mrDispOverlay.m:108-337 on the view ``v`` with the call's plan ``p`` (:func:`_plan`: the
    refusals decided already), in MATLAB's order and with its lines: the analysis installed
    (None when nothing was: 'Only N overlays found for M scans')."""
    if p.anal is not None:                                   # an analysis struct was passed
        view_set(v, "curGroup", p.group)
        view_set(v, "newAnalysis", p.anal)
    view_set(v, "curGroup", p.group)
    mlr.gui_set(v, "scanText", p.scans[0])
    mlr.disp(f"(mrDispOverlay) Num overlays: {p.n_overlays}")

    scans, maps = p.scans, p.maps
    date = datestr_now()
    built = []
    for k in range(p.n_overlays):
        o = MatStruct()
        o.name = p.overlay_name if p.n_overlays == 1 else str(p.overlay_names[k])
        o.function = ""
        o.groupName = p.group_name
        o.reconcileFunction = "defaultReconcileParams"
        data = np.empty((1, p.n_scans), dtype=object)
        o.data = data
        prm = MatStruct()
        if p.extra is not None:
            for f, val in p.extra.items():
                prm[f] = val
        prm.scanNum = None
        o.params = prm
        o.date = date
        o.range = p.ranges[k]
        o.clip = p.clips[k]
        o.colormap = p.cmaps[k]
        o.alpha = 1.0
        o.colormapType = p.types[k]
        o.interrogator = p.interrogator
        if p.n_overlays > 1:
            data[0, scans[0] - 1] = maps[k]
            prm.scanNum = float(scans[0])
        else:
            nums = []
            for i, s in enumerate(scans):
                if len(maps) > i:
                    data[0, s - 1] = maps[i]
                elif len(maps) == 1:
                    mlr.disp(f"(mrDispOverlay) Only 1 overlay passed in. Installing that overlay "
                             f"for scan {s}")
                    data[0, s - 1] = maps[0]
                else:
                    mlr.disp(f"(mrDispOverlay) Only {len(maps)} overlays found for {len(scans)} "
                             "scans")
                    return None
                nums.append(float(s))
            prm.scanNum = np.asarray(nums, dtype=float).reshape(1, -1) if len(nums) != 1 \
                else nums[0]
        built.append(o)

    if is_empty(view_get(v, "curAnalysis")):
        a = MatStruct()                                      # a bogus analysis
        a.name = p.anal_name
        a.type = p.anal_name
        a.groupName = p.group_name
        a.function = ""
        a.guiFunction = ""
        a.params = MatStruct(scanNum=float(scans[0]) if len(scans) == 1
                             else np.asarray(scans, dtype=float).reshape(1, -1))
        a.reconcileFunction = "defaultReconcileParams"
        a.overlays = MatStructArray(built, built[0].fieldnames, (1, len(built))) if built \
            else None
        a.curOverlay = 1.0
        a.date = date
        if p.has_d:
            a.d = cell_row([None] * (scans[0] - 1) + [p.d])
        view_set(v, "newAnalysis", a)
    else:
        for o in built:
            view_set(v, "newOverlay", o)
        if p.has_d:
            view_set(v, "newd", p.d, scans[0])

    if save_name is not None:
        from ..edit.filesave import save_analysis
        save_name = _text(save_name)
        view_set(v, "analysisName", save_name)
        save_analysis(v, save_name)

    view_set(v, "curGroup", p.group)
    view_set(v, "curScan", scans[0])
    if viewing:
        mlr.refresh_display(view_get(v, "viewNum"))
    cur = view_get(v, "curAnalysis")
    return None if is_empty(cur) else view_get(v, "analysis", cur)


#: MATLAB's name
mrDispOverlay = mr_disp_overlay


# ----------------------------------------------------------------------------------------------
# getMLRView
# ----------------------------------------------------------------------------------------------
def get_mlr_view(*args):
    """v = get_mlr_view()

    The view of the open mrLoadRet window -- the port of mrTools' getMLRView
    (mrLoadRet/View/getMLRView.m, Justin Gardner, 12/21/07): "a quick shortcut to 'steal' the
    view so that you can get information from the command line about what is being
    displayed".

        MATLAB:  v = getMLRView;
        Python:  v = get_mlr_view()

    Returns the window's view -- the one the window shows, not a copy: what a script sets with
    ``view_set(get_mlr_view(), ...)`` is the window's (MATLAB's viewSet writes the view back to
    the MLR global, so MATLAB's preferred usage, ``viewGet(getMLRView, ...)`` /
    ``viewSet(getMLRView, ...)`` anew each time, gives the same here) --; with several windows
    open (Window > New Window, or a second ``mr_disp_overlay`` call without a view) the last one
    opened, with MATLAB's line '(getView) Multiple figures open, returning last one'; None when
    no window is open (MATLAB's [], without a word). A window is open in this process while a
    call of ``mr_disp_overlay`` left one open (IPython, Jupyter, ``block=False``: see its help),
    or in the mrLoadRet program itself (a plugin's code). ``getMLRView`` is the same function.

    Typical use, after ``mr_disp_overlay(m, 1, 2)`` opened the window in IPython::

        v = get_mlr_view()
        view_get(v, "curScan"), view_get(v, "overlayNames")
        mr_disp_overlay(m2, 1, 2, get_mlr_view(), overlayName="second")   # the same window
        view_set(get_mlr_view(), "curOverlay", 1)                          # shown at once

    With an argument it prints this help and returns None (MATLAB's ``help getView`` -- sic).
    Unlike MATLAB's, it does not open the current folder's session when none is open (MATLAB's
    mrGlobals does, which is also why its '(getView) No current MLR is running' is never
    printed)."""
    if args:
        print(inspect.cleandoc(get_mlr_view.__doc__ or ""))
        return None
    views = [w for w in mlr.views if w is not None and _has_window(w)]
    if len(views) > 1:
        mlr.disp("(getView) Multiple figures open, returning last one")
    return views[-1] if views else None


#: MATLAB's name
getMLRView = get_mlr_view


# ----------------------------------------------------------------------------------------------
# maps from files (mrpytools disp-overlay)
# ----------------------------------------------------------------------------------------------
def map_name(path, frame=None, n_frames=1) -> str:
    """The overlay name of a map read from ``path``: the file's name without its extension(s)
    (.nii, .nii.gz, .img, .hdr, .mat) -- '<name> (frame k)' for the frames of a 4-D file."""
    base = os.path.basename(os.fspath(path))
    lower = base.lower()
    for ext in (".nii.gz", ".img.gz", ".nii", ".img", ".hdr", ".mat"):
        if lower.endswith(ext) and len(base) > len(ext):
            base = base[:-len(ext)]
            break
    return base if n_frames <= 1 or frame is None else f"{base} (frame {frame})"


def load_overlay_maps(v, paths, scan_num, group_num, *, use_sform=False, interp_method=None):
    """``(maps, names)`` for :func:`mr_disp_overlay` from image files made by other programs --
    read and checked against the scans as File > Import > Overlay does (edit/imports.py:
    mlrImageLoad, a 3-D file one frame, every frame of a 4-D file a map, the file's dimensions
    against each scan's): a map whose x, y and slices are the scan's goes in as it is (with
    ``use_sform`` -- importOverlay's useSform -- resampled through the file's sform into the
    scan when that differs from the scan's); one whose dimensions differ is resampled through
    its sform into the scan (importOverlay forces useSform then), with ``interp_method``
    (default: the interpMethod preference, else 'nearest', as importOverlay's dialog); and one
    whose dimensions differ while its sform is empty is refused (ValueError naming the file and
    the scan, importOverlay's reason) -- before anything is installed. So is a file whose header
    gives no frame (a 4-D image of 0 volumes: importOverlay's 'Could not import image because
    it has 0 frames').

    Which scan each map goes to follows mr_disp_overlay: one scan, every map an overlay of it;
    several scans, a map per scan in order, or one map for all of them (resampled for each scan
    when needed: then one map per scan is returned); any other count is refused. ``names``: the
    files' names (:func:`map_name`), one per map -- the default overlay names of ``mrpytools
    disp-overlay``. ``v`` is any view on the session (it only reads the scans' sizes and
    sforms); ``group_num`` a number or a name."""
    from ..edit.imports import image_frames, overlay_fit, scan_space_frame, _interp_pref
    if isinstance(group_num, str):
        g = view_get(v, "groupNum", group_num)
        if is_empty(g):
            raise ValueError(f"No group {group_num} in this session")
        group_num = g
    group = int(round(float(np.ravel(np.asarray(group_num, dtype=float))[0])))
    n_groups = int(view_get(v, "nGroups") or 0)
    if not 1 <= group <= n_groups:
        raise ValueError(f"No group {group} in this session (it has {n_groups})")
    group_name = view_get(v, "groupName", group)
    scans = _scans(scan_num)
    n_scans = int(view_get(v, "nScans", group) or 0)
    if not scans:
        raise ValueError("No scan given")
    bad = [s for s in scans if not 1 <= s <= n_scans]
    if bad:
        raise ValueError(f"Group {group_name} has no scan {bad[0]} (it has {n_scans})")
    if interp_method is None:
        interp_method = _interp_pref() or "nearest"
    items = []                                     # (name, frame data, header, path)
    for path in paths:
        path = os.fspath(path)
        if not os.path.isfile(path):
            raise ValueError(f"{path}: no such file")
        data, hdr, n_frames = image_frames(path)
        if hdr is None:
            raise ValueError(f"{path}: not an image mrTools can read (NIfTI .nii/.nii.gz, "
                             ".hdr/.img, or a .mat file holding one array)")
        if n_frames < 1:
            raise ValueError(f"{path}: its header gives {n_frames:g} frames (a 4-D image of no "
                             "volume), so it holds no map (File > Import > Overlay: 'Could not "
                             "import image because it has 0 frames')")
        for k in range(n_frames):
            items.append((map_name(path, k + 1, n_frames), np.array(data[:, :, :, k]), hdr,
                          path))
    if not items:
        raise ValueError("No maps given")
    if len(scans) == 1:
        pairs = [(it, scans[0]) for it in items]
    elif len(items) == 1:
        pairs = [(items[0], s) for s in scans]
    elif len(items) == len(scans):
        pairs = list(zip(items, scans))
    else:
        raise ValueError(f"{len(items)} maps for {len(scans)} scans: give one map per scan (in "
                         "the order of the scans), or one map for all of them")
    out = []
    for (name, frame, hdr, path), s in pairs:
        dim = [float(x) for x in np.ravel(hdr.dim)]
        dim = (dim + [1.0, 1.0, 1.0])[:3] if len(dim) < 3 else dim[:3]
        sform = hdr.get("sform")
        mismatch, empty_sform, scan_dims = overlay_fit(v, dim, sform, [s], group)
        if mismatch and empty_sform:
            raise ValueError(
                f"{path}: its dimensions ({_dims_text(dim)}) are not those of scan {s} of group "
                f"{group_name} ({_dims_text(scan_dims[:3])}) and its sform is empty, so it cannot "
                "be put into the scan (File > Import > Overlay refuses it too)")
        if mismatch or (use_sform and not is_empty(sform)):
            frame = scan_space_frame(v, frame, sform, s, interp_method, group)
        out.append((name, frame, s))
    if len(scans) > 1 and len(items) == 1:
        if all(f is out[0][1] for _, f, _ in out):
            return [out[0][1]], [out[0][0]]           # one map for all: mr_disp_overlay's form
        return [f for _, f, _ in out], [out[0][0]] * len(out)
    return [f for _, f, _ in out], [n for n, _, _ in out]


def _dims_text(dims) -> str:
    return " ".join(str(int(round(float(d)))) for d in dims)
