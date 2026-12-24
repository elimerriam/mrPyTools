"""The mrAlign window's Qt-free side: the alignment computed in the background, the menu items'
commands and their enabling, and the window's place in MATLAB's units.

gui/alignwindow.py is the window (a replica of mrAlignGUI.fig); everything here runs and is
tested without Qt.

* :class:`AlignmentRunner` -- Compute Alignment (and Compute Coarse Alignment, the Advanced
  Alignment Menu's buttons) as MATLAB's computeAlignment runs it, but in a worker thread:
  align/compute.py's :class:`~mrpytools.align.compute.AlignmentRun` is stepped there, and every
  event it returns is handed to the window's thread (``post``): the wait bar ('Computing
  alignment...', mrWaitBar), the displayed steps (Display Alignment Steps: a redraw), the
  messages (mrWarnDlg / mrMsgBox), MATLAB's questions (questdlg, asked in the window's thread;
  the run goes on in a new worker step with the answer) and the end. One run at a time: Compute
  while one runs says MATLAB's '(computeAlignment) An alignment is already being computed'.
  Stop Computing sets ``state.stop_computing_alignment`` (align/manual.py stop_computing), which
  the run reads where MATLAB's loops do -- a Stop pressed before the iterations start is applied
  by the worker at their first event, before it computes one --; the window stays usable
  meanwhile (MATLAB's drawnow runs the menus' callbacks while it computes). A question, the end
  and an error wait while the window says it cannot handle them (``can_handle``: a modal dialog
  is open) and are tried again every :data:`RETRY_SECONDS`. Closing the window abandons the run
  (:meth:`AlignmentRunner.abandon`: it waits for the worker's step to end; the state goes back to
  what it was before the run, unless the run had already ended its iterations with the
  alignment kept -- its last phase, or its end not handled yet --: that alignment stays, as
  align/compute.py AlignmentRun.close keeps it). The same runner steps an alignment computed
  by an external program (Compute Alignment with > ANTs / AFNI / FSL FLIRT / FreeSurfer
  bbregister; :meth:`AlignmentRunner.start_external`): align/external.py's
  :class:`~mrpytools.align.external.ExternalRun` follows AlignmentRun's protocol -- the wait
  bar while the program runs, Stop Computing (the program is ended, the alignment unchanged),
  its questions and messages.
* :func:`menu_dispatch` -- what each menu item of mrAlignGUI.fig (align/state.py MENU_TAGS)
  runs: the MENU_COMMANDS tables of align/fileops.py, manual.py and session_export.py, the
  Talairach and Check Alignment menus, the Compute items with the runner as their
  ``compute`` / ``stop`` hooks, and the port's 'Compute Alignment with' items
  (align/external.py MENU_COMMANDS, started through the runner).
* :func:`menu_enabled` -- each item's Enable (``state.gui.menu_enabled``, as the commands set
  it), and the items that wait while an alignment computes (:data:`RUN_DISABLED`).
* :data:`CONTROLS`, :data:`FIGURE_POSITION`, :data:`AXES_POSITION` -- mrAlignGUI.fig's layout
  (read with io/matfile.py); :func:`figloc_geometry` / :func:`geometry_figloc` -- MATLAB's
  figure Position in characters (the .fig's Units, so also what mrSetFigLoc('mrAlignGUI', ...)
  stores in ~/.mrDefaults.mat, shared with MATLAB) to and from a window's geometry in pixels,
  with MATLAB's character in pixels :data:`MATLAB_CHAR_SIZE` (7.04 x 15.04, measured on the
  user's Mac); :func:`saved_figloc` -- what File > Quit saves.

Threading: the worker never touches Qt or ``mlr``: it calls ``run.step()`` and ``post(fn)``,
which must make ``fn()`` run in the window's thread (gui/alignwindow.py: a Qt signal with a queued
connection, as gui/jobs.py's; tests: a list the test drains). Everything else -- the questions,
the wait bar, the messages, the end -- runs in the window's thread. The run calls
``state.request_refresh()`` once at its end from the worker thread (align/compute.py): the
window's refresh hook hands that to its own thread too. Of the runner's own values only the
pending Stop is changed from both threads (:meth:`AlignmentRunner.stop` in the window's thread,
the worker applying it), under a lock.
"""

from __future__ import annotations

import functools
import logging
import math
import threading

import numpy as np

from .compute import QUESTION_TITLES, AlignmentRun
from .state import MENU_TAGS

__all__ = ["AlignmentRunner", "menu_dispatch", "menu_enabled", "advanced_button_labels",
           "figloc_geometry", "geometry_figloc", "fit_geometry", "valid_figloc", "saved_figloc",
           "matlab_char_size", "RUN_DISABLED", "ADVANCED_RUN_DISABLED", "MENU_LABELS",
           "WINDOW_TAGS", "CONTROLS", "FIGURE_POSITION", "AXES_POSITION", "ALREADY_COMPUTING",
           "CANCELLING", "PROGRESS_TEXT", "RUN_TITLES", "RETRY_SECONDS", "MATLAB_CHAR_SIZE"]

log = logging.getLogger("mrpytools.align")

#: computeAlignment's refusal while one computes (its mrWarnDlg text)
ALREADY_COMPUTING = "(computeAlignment) An alignment is already being computed"
#: stopComputingMenuItem_Callback's warning
CANCELLING = ("(mrAlignGUI) Cancelling alignment computation. This might take some time. Please "
              "wait...")
#: computeAlignment's wait bar
PROGRESS_TEXT = "Computing alignment..."
#: the menu item a run was started from, by resolution (the error dialog's title; a run by an
#: external program brings its own: ExternalRun.title)
RUN_TITLES = {"coarse": "Compute Coarse Alignment", "fine": "Compute Alignment"}
#: a question, the end or an error of a run that the window cannot handle now (a modal dialog is
#: open: ``can_handle``) is tried again after this many seconds (gui/jobs.py's job ends: 250 ms)
RETRY_SECONDS = 0.25
#: the events that wait for ``can_handle`` (the others -- the wait bar, a redraw, a message --
#: are handled at once, also under a modal dialog)
_DEFERRABLE = frozenset({"question", "done", "error"})

#: the label of every menu item of mrAlignGUI.fig, by Tag (MENU_TAGS; the submenus too)
MENU_LABELS = {tag: label for _menu, (_title, items) in MENU_TAGS.items()
               for tag, label, _sep, _enabled in items}

#: the menu items the window runs itself (File > Quit needs the window's position and closes it)
WINDOW_TAGS = frozenset({"quitMenuItem"})

#: the menu items disabled while an alignment computes in the background (MATLAB leaves them on,
#: its drawnow running them in the middle of computeAlignment): the run computes on the images
#: and the alignment it read when it started and puts its result into the state at its end, so
#: a load or import would get the old pair's alignment, a manual change or Undo would be
#: overwritten, a save or export would write the half-computed alignment the display shows, and
#: Check Alignment would compute -- in the window's thread -- and keep corrected volumes of it.
#: Compute (it warns as MATLAB's does), Stop Computing, the Advanced Alignment Menu, the crop
#: region (read at a run's start), Set Base Coordinate Frame, Write Tif, Preferences, the
#: Talairach menu and Quit stay on.
RUN_DISABLED = frozenset({
    "loadVolMenuItem", "loadInplaneMenuItem", "loadSourceAsDestination",
    "importMenu", "importAlignMenuItem", "composeAlignmentMenuItem", "importOldAlignMenuItem",
    "importAlignFromFlirtMenuItem",
    "saveAlignMenuItem", "saveAlignToFileMenuItem", "saveAlignedSourceMenuItem",
    "saveResampledDestination",
    "exportMenu", "exportAlignMenuItem", "exportOldAlignMenuItem", "exportMrLoadRet4",
    "initializeIdentityMenuItem", "flipXMenuItem", "flipYMenuItem", "flipZMenuItem",
    "swapXYmenuItem", "swapYZmenuItem", "swapXZmenuItem", "setSform", "setSourceToDestination",
    "initializeFromQformMenuItem", "undoLastAlignmentMenuItem",
    "showMosaicMenuItem", "jointHistogramMenuItem",
})

#: the Advanced Alignment Menu's buttons disabled while an alignment computes (the rows of
#: align/manual.py advanced_alignment_params_info that do what disabled menu items do)
ADVANCED_RUN_DISABLED = ("identity", "qform", "sform", "undo")

#: mrAlignGUI.fig's figure Position, [left bottom width height] in characters (its Units)
FIGURE_POSITION = (128.16666666666666, 0.5714285714285714, 99.83333333333333, 53.857142857142854)
#: the image axes' Position, normalized to the figure ([left bottom width height])
AXES_POSITION = (-0.0017482517482517485, 0.14683153013910352, 1.0087412587412588,
                 0.857805255023184)
#: mrAlignGUI.fig's uicontrols in its order: (Tag, Style, String, Position in characters,
#: FontSize). The twelve arrows have no Style in the .fig (a pushbutton) nor FontSize (10).
CONTROLS = (
    ("sagittalRadioButton", "radiobutton", "sagittal", (1.6, 5.666666666666666, 14.0, 2.0), 12.0),
    ("coronalRadioButton", "radiobutton", "coronal", (1.6, 3.75, 14.0, 2.0), 12.0),
    ("axialRadioButton", "radiobutton", "axial", (1.6, 1.833333333333333, 14.0, 2.0), 12.0),
    ("sliceSlider", "slider", "", (15.8, 4.583333333333332, 28.8, 1.6666666666666665), 10.0),
    ("transX", "edit", "", (64.0, 4.3, 7.0, 1.8), 10.0),
    ("transY", "edit", "", (76.5, 4.3, 7.0, 1.8), 10.0),
    ("transZ", "edit", "", (89.0, 4.3, 7.0, 1.8), 10.0),
    ("rotX", "edit", "", (64.0, 0.8, 7.0, 1.8), 10.0),
    ("rotY", "edit", "", (76.5, 0.8, 7.0, 1.8), 10.0),
    ("rotZ", "edit", "", (89.0, 0.8, 7.0, 1.8), 10.0),
    ("transparencySlider", "slider", "", (15.8, 1.083333333333333, 28.8, 1.6666666666666665),
     10.0),
    ("transparencyText", "text", "Alpha", (15.8, 2.75, 14.0, 1.5), 12.0),
    ("rotText", "text", "Rotation", (62.4, 2.666666666666666, 15.0, 1.5), 12.0),
    ("transText", "text", "Translation", (62.4, 6.166666666666666, 15.0, 1.5), 12.0),
    ("sliceText", "text", "Slice", (15.8, 6.333333333333332, 14.0, 1.5), 12.0),
    ("overlayButton", "togglebutton", "Overlay", (47.2, 0.9166666666666665, 12.0, 2.0), 12.0),
    ("transposeButton", "togglebutton", "Transpose", (45.8, 5.583333333333332, 15.0, 2.0), 12.0),
    ("flipButton", "togglebutton", "Flip", (48.2, 3.25, 10.0, 2.0), 12.0),
    ("Rot1L", "pushbutton", "<", (61.833333333333336, 0.8, 2.0, 1.8), 10.0),
    ("Rot1R", "pushbutton", ">", (71.16666666666666, 0.8, 2.0, 1.8), 10.0),
    ("Rot2L", "pushbutton", "<", (74.33333333333333, 0.8, 2.0, 1.8333333333333333), 10.0),
    ("pushbutton5", "pushbutton", ">", (83.76666666666667, 0.8, 2.0, 1.8333333333333333), 10.0),
    ("Rot3L", "pushbutton", "<", (86.83333333333333, 0.8333333333333333, 2.0,
                                  1.8333333333333333), 10.0),
    ("Rot3R", "pushbutton", ">", (96.33333333333333, 0.8333333333333333, 2.0,
                                  1.8333333333333333), 10.0),
    ("Trans1L", "pushbutton", "<", (61.833333333333336, 4.3, 2.0, 1.8333333333333333), 10.0),
    ("Trans1R", "pushbutton", ">", (71.16666666666666, 4.3, 2.0, 1.8333333333333333), 10.0),
    ("Trans2L", "pushbutton", "<", (74.33333333333333, 4.3, 2.0, 1.8333333333333333), 10.0),
    ("Trans2R", "pushbutton", ">", (83.83333333333333, 4.3, 2.0, 1.8333333333333333), 10.0),
    ("Trans3L", "pushbutton", "<", (86.83333333333333, 4.3, 2.0, 1.8333333333333333), 10.0),
    ("Trans3R", "pushbutton", ">", (96.16666666666667, 4.3, 2.0, 1.8333333333333333), 10.0),
)


# ==============================================================================================
# the alignment in the background
# ==============================================================================================
def _start_thread(target, *args):
    """A worker thread, started. Not a daemon: Python waits for it at exit, so it is never
    killed half-way through a step (the window abandons the run and waits when it closes)."""
    t = threading.Thread(target=target, args=args, name="mrAlign computeAlignment")
    t.start()
    return t


def _default_ask(key, title, text, choices, default):
    from ..core.mlr import mlr
    return mlr.ui.ask_question(text, list(choices), default)


def _default_progress(text):
    from ..core.mlr import mlr
    return mlr.ui.progress(text, cancellable=True, background=True)


def _default_join(thread, timeout):
    thread.join(timeout)


class AlignmentRunner:
    """computeAlignment for the window: one :class:`~mrpytools.align.compute.AlignmentRun` at a
    time, stepped in a worker thread (module docstring).

    ``post(fn)`` -- called in the worker thread -- must make ``fn()`` run in the window's
    thread. The hooks run there: ``ask(key, title, text, choices, default) -> answer`` (questdlg;
    default ``mlr.ui.ask_question``), ``progress(text) -> ProgressHandle`` (mrWaitBar; default
    ``mlr.ui.progress(text, cancellable=True, background=True)``: its Cancel is Stop Computing),
    ``on_display(xform)`` (a displayed step: redraw), ``on_message(kind, text)`` (default
    ``mlr.warn`` / ``mlr.disp``), ``on_state(event, result)`` with event 'started', then
    'finished' (``result`` computeAlignment's output xform, None when declined or refused),
    'failed' (the error was reported) or 'abandoned' (``result`` the alignment the run left in
    the state, None when it left none: :meth:`abandon`). ``can_handle() -> bool``: whether a
    question, the end or an error may be handled now (the window: no modal dialog is open, no
    command waits half-way); when not, ``defer(fn)`` runs the event again later in the window's
    thread (default: :data:`RETRY_SECONDS` later through ``post``). ``join(thread, timeout)``
    waits for a worker when the run is abandoned (default ``thread.join``; the window paints
    meanwhile). ``start_thread(target, *args)`` starts a worker (tests pass one that runs it at
    once)."""

    def __init__(self, state, post, *, ask=None, progress=None, on_display=None,
                 on_message=None, on_state=None, start_thread=None, can_handle=None,
                 defer=None, join=None):
        self.state = state
        self._post = post
        self._ask = ask or _default_ask
        self._progress_factory = progress or _default_progress
        self._on_display = on_display
        self._on_message = on_message
        self._on_state = on_state
        self._start_thread = start_thread or _start_thread
        self._can_handle = can_handle
        self._defer = defer or self._default_defer
        self._join = join or _default_join
        self.run = None                 # the run computing, until its end is handled
        self.resolution = None          # 'fine' / 'coarse'; None for an external program's run
        self.title = None               # the menu item the run was started from (error dialog)
        self.result = None              # the last run's output xform
        self.closed = False             # shut down: no more runs
        self._thread = None
        self._gen = 0                   # events of an earlier generation are stale
        self._bar = None
        self._loop_started = False      # the run reached its iterations (its first wait bar)
        self._lock = threading.Lock()   # (the pending Stop: set here, applied by the worker)
        self._stop_pending = False      # Stop pressed before the iterations started
        self._asking = False

    # -- the window's side ------------------------------------------------------------------
    @property
    def busy(self) -> bool:
        """True from :meth:`start` until the run's end has been handled."""
        return self.run is not None

    @property
    def asking(self) -> bool:
        """True while one of MATLAB's questions waits for the user's answer."""
        return self._asking

    def start(self, resolution="fine") -> bool:
        """computeAlignment(resolution): start a run ('fine' or 'coarse') in a worker thread.
        While one runs: MATLAB's warning and nothing else. Returns whether it started."""
        def make_run():
            if resolution not in RUN_TITLES:
                raise ValueError(f"computeAlignment: resolution {resolution!r} ('fine' or "
                                 "'coarse')")
            return AlignmentRun(self.state, resolution)
        return self._begin(make_run, resolution, RUN_TITLES.get(resolution))

    def start_external(self, method, params=None) -> bool:
        """Compute Alignment with > ``method`` ('ants', 'afni', 'flirt', 'bbregister';
        align/external.py METHODS) with the parameters ``params`` (its dialog's values; None: the
        defaults): an :class:`~mrpytools.align.external.ExternalRun` started in a worker thread,
        stepped as :meth:`start`'s run is. While a run computes: MATLAB's warning and nothing
        else. Returns whether it started (a method or a parameter value the program does not
        have raises ValueError, nothing started)."""
        def make_run():
            from .external import ExternalRun
            return ExternalRun(self.state, method, params)
        return self._begin(make_run, None)

    def _begin(self, make_run, resolution, title=None) -> bool:
        """Start the run ``make_run()`` returns (called only when one may start: it may raise)
        in a worker thread. ``title``: the menu item, for the error dialog (default: the run's
        own ``title``)."""
        from ..core.mlr import mlr
        if self.closed:
            return False
        if self.run is not None:
            mlr.warn(ALREADY_COMPUTING)
            return False
        run = make_run()
        self._gen += 1
        self.run = run
        self.resolution = resolution
        self.title = title or getattr(run, "title", None)
        self._loop_started = False
        with self._lock:
            self._stop_pending = False
        self._tell("started", None)
        try:
            self._spawn()
        except Exception as e:  # noqa: BLE001  (no worker: the run cannot go on -- 'failed')
            try:
                run.close()
            except Exception:  # noqa: BLE001
                log.debug("(AlignmentRunner) could not close the run", exc_info=True)
            self._fail(e)
            return False
        return True

    def stop(self):
        """Stop Computing (the menu item, the Advanced Alignment Menu's button, the wait bar's
        Cancel): align/manual.py stop_computing -- the stop flag and MATLAB's warning while the
        iterations run, '(mrAlignGUI) No Alignment Computation is running' otherwise. A run
        that has not reached its iterations yet (correcting the source's intensity, or a
        question before them) is stopped as soon as they start (MATLAB's flag is cleared when
        they start, and its Stop then says no computation is running): MATLAB's warning now,
        the flag set by the worker at the iterations' first event, before it computes one
        (:meth:`_apply_pending_stop`): no iteration runs."""
        from ..core.mlr import mlr
        from .manual import stop_computing
        st = self.state
        warn = False
        with self._lock:
            direct = self.run is None or st.currently_computing_alignment or self._loop_started
            if not direct and not self._stop_pending:
                self._stop_pending = warn = True
        if direct:
            stop_computing(st)
        elif warn:
            mlr.warn(CANCELLING)

    def abandon(self, timeout=None) -> bool:
        """The window closes: the running alignment is given up -- the worker's step is waited
        for (at most ``timeout`` seconds, through the ``join`` hook), every event it posted or
        still posts is ignored, and the run is closed (align/compute.py AlignmentRun.close).
        While it iterates or waits for an answer, the state goes back to what it was before the
        run. Once its iterations have ended with the alignment kept (its last phase: the volume
        corrected again for Check Alignment), or when it has finished and its end is still
        waiting to be handled, the new alignment stays in the state (the corrected volumes only
        if the run made them): 'abandoned' reports it as ``result`` (and :attr:`result` keeps
        it), None when the run left nothing. True if no worker is left running (one that
        outlives the wait finishes its step and stops; the run is then not closed, and what
        that step leaves in the state is not reported)."""
        run, thread = self.run, self._thread
        if run is None:
            return True
        self._gen += 1                  # (stale from now on)
        self._close_bar()
        with self._lock:
            self._stop_pending = False
        done = True
        if thread is not None and thread is not threading.current_thread():
            try:
                self._join(thread, timeout)
            except Exception:  # noqa: BLE001  (the wait failed: wait the plain way)
                log.debug("(AlignmentRunner) the join hook failed", exc_info=True)
                thread.join(timeout)
            done = not thread.is_alive()
        result = None
        if done:
            try:
                run.close()
            except Exception:  # noqa: BLE001  (a generator still running: left to finish)
                log.debug("(AlignmentRunner) could not close the run", exc_info=True)
                done = False
            else:
                if run.result is not None:
                    result = np.array(run.result, dtype=float)
        self.run = None
        self._thread = None
        self._loop_started = False
        if result is not None:
            self.result = result
        self._tell("abandoned", result)
        return done

    def shutdown(self, timeout=None) -> bool:
        """:meth:`abandon`, and no run starts any more."""
        self.closed = True
        return self.abandon(timeout)

    # -- the worker ---------------------------------------------------------------------------
    def _spawn(self):
        self._thread = self._start_thread(self._work, self.run, self._gen)

    def _stale(self, gen) -> bool:
        return gen != self._gen

    def _work(self, run, gen):
        """The worker: step the run and hand each event to the window's thread, until a
        question (answered there, then a new worker goes on) or the end. A Stop pressed before
        the iterations started is applied here as soon as a step returns from inside them -- the
        first wait bar, before the next step computes an iteration. Touches neither Qt nor
        ``mlr``."""
        while True:
            if self._stale(gen):
                return
            try:
                ev = run.step()
            except BaseException as e:  # noqa: BLE001  (reported in the window's thread)
                if not self._stale(gen):
                    self._deliver(run, gen, ("error", e))
                return
            if self._stale(gen):
                return
            self._apply_pending_stop()
            self._deliver(run, gen, ev)
            if ev[0] in ("question", "done"):
                return

    def _apply_pending_stop(self) -> bool:
        """(the worker) A Stop pressed before the iterations started (:meth:`stop`) takes effect
        once they run: MATLAB's stop flag is set. True if it was applied now."""
        with self._lock:
            if self._stop_pending and self.state.currently_computing_alignment:
                self._stop_pending = False
                self.state.stop_computing_alignment = True
                return True
        return False

    def _deliver(self, run, gen, ev):
        try:
            self._post(functools.partial(self._event, run, gen, ev))
        except BaseException:  # noqa: BLE001  (nobody to tell: the window is gone)
            log.debug("(AlignmentRunner) could not deliver %r", ev[0], exc_info=True)

    def _default_defer(self, fn):
        """``defer`` without the window's: ``fn`` posted again :data:`RETRY_SECONDS` later."""
        def repost():
            try:
                self._post(fn)
            except BaseException:  # noqa: BLE001  (nobody to tell: the window is gone)
                log.debug("(AlignmentRunner) could not post a deferred event", exc_info=True)
        t = threading.Timer(RETRY_SECONDS, repost)
        t.daemon = True
        t.start()

    # -- the window's thread ------------------------------------------------------------------
    def _may_handle(self) -> bool:
        if self._can_handle is None:
            return True
        try:
            return bool(self._can_handle())
        except Exception:  # noqa: BLE001  (a broken hook must not hold the run for ever)
            log.debug("(AlignmentRunner) can_handle failed", exc_info=True)
            return True

    def _event(self, run, gen, ev):
        """An event of the run, in the window's thread. A question, the end or an error waits
        while ``can_handle()`` says no (a modal dialog's event loop delivered it: MATLAB's
        question would open on top of that dialog) and is handled when it says yes; the run
        sends nothing after them, so the events keep their order."""
        if self._stale(gen) or run is not self.run or self.closed:
            return                      # abandoned meanwhile
        kind = ev[0]
        if kind in _DEFERRABLE and not self._may_handle():
            try:
                self._defer(functools.partial(self._event, run, gen, ev))
                return
            except Exception:  # noqa: BLE001  (cannot wait: handled now)
                log.debug("(AlignmentRunner) could not defer %r", kind, exc_info=True)
        try:
            if kind == "progress":
                self._progress(ev[1], ev[2])
            elif kind == "display":
                if self._on_display is not None:
                    self._on_display(ev[1])
            elif kind == "message":
                self._message(ev[1], ev[2])
            elif kind == "question":
                self._question(run, gen, ev)
            elif kind == "done":
                self._finish("finished", ev[1])
            elif kind == "error":
                self._fail(ev[1])
        except Exception as e:  # noqa: BLE001  (never raise into the event loop)
            from ..core.ui import report_error
            report_error(e, "(computeAlignment)")
            if self.run is run and kind in _DEFERRABLE:
                # (the run cannot go on: it waits for an answer nobody will give)
                try:
                    run.close()
                except Exception:  # noqa: BLE001
                    pass
                self._finish("failed", None)

    def _progress(self, fraction, text):
        """mrWaitBar: fraction 0 opens the bar (a new one each round of iterations, as
        computeAlignment's), others move it, None closes it (mrCloseDlg). The first bar marks
        the start of the iterations for :meth:`stop` (a Stop pressed before them is applied by
        the worker: :meth:`_apply_pending_stop`)."""
        if fraction is None:
            self._close_bar()
            return
        self._loop_started = True
        bar = self._bar
        if bar is None or bar.closed:
            bar = self._bar = self._progress_factory(str(text or PROGRESS_TEXT))
            if getattr(bar, "cancellable", False):
                bar.on_cancel(self.stop)
        bar.update(fraction, text)

    def _close_bar(self):
        """mrCloseDlg; a bar that fails to close (its window already gone) is forgotten all the
        same -- the run's end must still be reported."""
        bar, self._bar = self._bar, None
        if bar is not None:
            try:
                bar.close()
            except Exception:  # noqa: BLE001
                log.debug("(AlignmentRunner) could not close the wait bar", exc_info=True)

    def _message(self, kind, text):
        if self._on_message is not None:
            self._on_message(kind, text)
            return
        from ..core.mlr import mlr
        (mlr.warn if kind == "warn" else mlr.disp)(text)

    def _question(self, run, gen, ev):
        """questdlg in the window's thread, then the answer and a new worker step. The dialog's
        title: the run's own ``question_titles`` (an external program's run), else
        computeAlignment's QUESTION_TITLES."""
        _, key, text, choices, default = ev
        titles = getattr(run, "question_titles", None) or QUESTION_TITLES
        self._asking = True
        try:
            answer = self._ask(key, titles.get(key, ""), text, tuple(choices), default)
        finally:
            self._asking = False
        if self._stale(gen) or run is not self.run or self.closed:
            return                      # abandoned while the question was up
        run.answer(answer)
        self._spawn()

    def _fail(self, error):
        from ..core.ui import report_error
        title = self.title or RUN_TITLES.get(self.resolution, "Compute Alignment")
        self._finish("failed", None, before=lambda: report_error(error, title=title))

    def _finish(self, outcome, result, before=None):
        """The run's end, whatever happens on the way: ``before()`` (the error's report) and the
        wait bar's closing cannot keep ``outcome`` from being told."""
        self.run = None
        self._thread = None
        self._loop_started = False
        with self._lock:
            self._stop_pending = False
        self._close_bar()
        if outcome == "finished":
            self.result = result
        if before is not None:
            try:
                before()
            except Exception:  # noqa: BLE001
                log.exception("(AlignmentRunner) reporting the run's %s failed", outcome)
        self._tell(outcome, result)

    def _tell(self, event, result):
        if self._on_state is None:
            return
        try:
            self._on_state(event, result)
        except Exception as e:  # noqa: BLE001
            from ..core.ui import report_error
            report_error(e, f"(computeAlignment: {event})")


# ==============================================================================================
# the menus
# ==============================================================================================
def _external_command(state, runner, command):
    """A 'Compute Alignment with' item for the window: while an alignment computes, MATLAB's
    refusal at once (before the program's dialog would open); otherwise ``command`` (an entry
    of align/external.py MENU_COMMANDS) with the runner as its ``compute`` hook -- its dialog,
    then the run in the background (:meth:`AlignmentRunner.start_external`)."""
    def run():
        from ..core.mlr import mlr
        if runner.busy:
            mlr.warn(ALREADY_COMPUTING)
            return False
        return command(state, compute=runner.start_external)
    return run


def menu_dispatch(state, runner, *, on_tal_done=None, overrides=None) -> dict:
    """Tag -> a function of no argument running that menu item of mrAlignGUI.fig on ``state``
    (every item of align/state.py MENU_TAGS but the submenus and :data:`WINDOW_TAGS`):

    * the MENU_COMMANDS of align/fileops.py, manual.py and session_export.py, called as
      ``fn(state)``;
    * Compute Coarse Alignment / Compute Alignment: manual.coarse_alignment /
      fine_alignment with ``compute=runner.start`` (the run in the background); Stop
      Computing: ``runner.stop``; Advanced Alignment Menu: manual.advanced_alignment_menu with
      the runner's start and stop as its buttons' hooks;
    * Compute Alignment with > ANTs / AFNI / FSL FLIRT / FreeSurfer bbregister (the port's
      items, state.PORT_ONLY_TAGS): align/external.py's MENU_COMMANDS with
      ``compute=runner.start_external`` (:func:`_external_command`: the program's dialog, then
      the run in the background; MATLAB's refusal while an alignment computes);
    * Talairach > Set Talairach Tranform: talairach.set_tal_xform (``on_done``: the tool's end,
      e.g. the window's resync); Check Alignment > Show Mosaic / Joint Histogram:
      checkfig.show_check_alignment / show_joint_histogram.

    ``overrides``: Tag -> function, put in last (the window's own Advanced Alignment Menu,
    which raises the open dialog)."""
    from . import checkfig, external, fileops, manual, session_export, talairach
    out = {}
    for table in (fileops.MENU_COMMANDS, manual.MENU_COMMANDS, session_export.MENU_COMMANDS):
        for tag, fn in table.items():
            out[tag] = functools.partial(fn, state)
    out["coarseAlignmentMenuItem"] = functools.partial(manual.coarse_alignment, state,
                                                       compute=runner.start)
    out["fineAlignmentMenuItem"] = functools.partial(manual.fine_alignment, state,
                                                     compute=runner.start)
    out["stopComputingMenuItem"] = runner.stop
    out["advancedAlignmentMenuItem"] = functools.partial(
        manual.advanced_alignment_menu, state, compute=runner.start, stop=runner.stop)
    for tag, fn in external.MENU_COMMANDS.items():
        out[tag] = _external_command(state, runner, fn)
    out["setTalXform"] = functools.partial(talairach.set_tal_xform, state, on_done=on_tal_done)
    out["showMosaicMenuItem"] = functools.partial(checkfig.show_check_alignment, state)
    out["jointHistogramMenuItem"] = functools.partial(checkfig.show_joint_histogram, state)
    for tag in WINDOW_TAGS:
        out.pop(tag, None)
    out.update(overrides or {})
    return out


def menu_enabled(state, busy=False) -> dict:
    """Enable of every menu item (and the submenus) by Tag: ``state.gui.menu_enabled`` --
    the .fig's, as the commands change it (Reload Source as Destination after a source is
    loaded, Set Talairach Tranform and Set Base Coordinate Frame after a destination, Export
    Talairach once the destination has a vol2tal) -- with :data:`RUN_DISABLED` off while an
    alignment computes (``busy``)."""
    out = {tag: bool(state.gui.menu_enabled.get(tag, True)) for tag in MENU_LABELS}
    if busy:
        for tag in RUN_DISABLED:
            out[tag] = False
    return out


def advanced_button_labels(state, names=ADVANCED_RUN_DISABLED) -> dict:
    """The Advanced Alignment Menu's push buttons' texts (their buttonString) by row name, for
    the rows ``names`` (align/manual.py advanced_alignment_params_info)."""
    from .manual import advanced_alignment_params_info
    out = {}
    for row in advanced_alignment_params_info(state):
        if row and row[0] in names:
            for item in row[1:]:
                if isinstance(item, str) and item.startswith("buttonString="):
                    out[row[0]] = item[len("buttonString="):]
    return out


# ==============================================================================================
# the window's place: MATLAB's figure Position in characters
# ==============================================================================================
#: MATLAB's character unit in screen pixels (width, height) -- the Units of mrAlignGUI.fig's
#: Position and so of figloc.mrAlignGUI in ~/.mrDefaults.mat (mrSetFigLoc of
#: ``get(handles.figure1,'Position')``), which MATLAB's mrAlign and this one share. MATLAB defines
#: it from its default uicontrol font (the width of an 'x', the distance between two lines'
#: baselines; a MATLAB pixel on macOS is a Qt logical pixel). MEASURED on the user's Mac (MATLAB
#: R2025b, 2026-12-01, validation/reference_mraligndisplay.mat, checkfig: checkAlignmentGUI's
#: figure at [731 396 1245 529] pixels = [103.6932 26.2633 176.8466 35.1729] characters, so
#: 1245/176.8466 = 7.04 and 529/35.1729 = 15.04, and MATLAB's 1-based pixel origin: 731 =
#: 1 + 103.6932*7.04, 396 = 1 + 26.2633*15.04 -- the conversion below). The night's assumption
#: was 5 x 13 (a reviewer's estimate). Only the conversion of figure positions uses it; the
#: window's controls are laid out in the application font's characters (gui/alignwindow.py).
MATLAB_CHAR_SIZE = (7.04, 15.04)


def matlab_char_size() -> tuple:
    """:data:`MATLAB_CHAR_SIZE` (read when called: tests may change it)."""
    cw, ch = (float(v) for v in MATLAB_CHAR_SIZE)
    return cw, ch


def valid_figloc(position) -> bool:
    """A figure Position worth using: four finite numbers, a positive width and height."""
    try:
        p = [float(v) for v in np.ravel(np.asarray(position, dtype=float))]
    except (TypeError, ValueError):
        return False
    return len(p) == 4 and all(math.isfinite(v) for v in p) and p[2] > 0 and p[3] > 0


def figloc_geometry(position, char_size, screen) -> tuple:
    """MATLAB's figure ``Position`` [left bottom width height] in characters -> the window's
    client area (x, y, width, height) in pixels, Qt's way: from the top left of the screen,
    y down. ``char_size`` (width, height) of a character in pixels (MATLAB's character unit:
    the width of an 'x', the distance between two lines' baselines); ``screen`` (x, y, width,
    height) of the primary screen, whose bottom left is MATLAB's origin."""
    left, bottom, width, height = (float(v) for v in np.ravel(position)[:4])
    cw, ch = (float(v) for v in char_size)
    sx, sy, _sw, sh = (float(v) for v in screen)
    w = width * cw
    h = height * ch
    return (sx + left * cw, sy + sh - bottom * ch - h, w, h)


def geometry_figloc(geometry, char_size, screen) -> list:
    """The inverse of :func:`figloc_geometry`: the window's client area (x, y, width, height)
    in pixels -> MATLAB's figure Position [left bottom width height] in characters (what
    mrSetFigLoc('mrAlignGUI', get(handles.figure1,'Position')) saves)."""
    x, y, w, h = (float(v) for v in geometry)
    cw, ch = (float(v) for v in char_size)
    sx, sy, _sw, sh = (float(v) for v in screen)
    return [(x - sx) / cw, (sy + sh - (y + h)) / ch, w / cw, h / ch]


def saved_figloc(geometry, minimum, placed, char_size, screen) -> list:
    """What File > Quit saves as figloc.mrAlignGUI: the window's client area ``geometry`` (x,
    y, width, height in pixels) as MATLAB's figure Position in characters
    (:func:`geometry_figloc`) -- except a width or height the window has only because it cannot
    be smaller: when it is at its ``minimum`` (width, height in pixels: what its controls need,
    more than the .fig's 99.8 characters of MATLAB's) and the Position it was ``placed`` with
    (characters; None: unknown) asked for less, that smaller size is saved, the window's top
    left corner kept. MATLAB's mrAlign then opens at the size it had, not at this window's
    least one; a window the user made larger saves its own size."""
    x, y, w, h = (float(v) for v in geometry)
    if placed is not None and valid_figloc(placed):
        cw, ch = (float(v) for v in char_size)
        pw, ph = (float(v) for v in np.ravel(np.asarray(placed, dtype=float))[2:4])
        pw, ph = pw * cw, ph * ch
        min_w, min_h = (float(v) for v in minimum)
        if w <= min_w + 1 and pw < w:
            w = pw
        if h <= min_h + 1 and ph < h:
            h = ph
    return geometry_figloc((x, y, w, h), char_size, screen)


def fit_geometry(geometry, available, top_margin=0.0) -> tuple:
    """A window's client area (x, y, width, height) moved -- and, if larger, shrunk -- into
    ``available`` (x, y, width, height: the screen without its menu bar and Dock), with
    ``top_margin`` pixels left above it for the title bar."""
    x, y, w, h = (float(v) for v in geometry)
    ax, ay, aw, ah = (float(v) for v in available)
    ay, ah = ay + top_margin, ah - top_margin
    w, h = min(w, aw), min(h, ah)
    x = min(max(x, ax), ax + aw - w)
    y = min(max(y, ay), ay + ah - h)
    return (x, y, w, h)
