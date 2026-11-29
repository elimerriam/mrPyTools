"""Running an analysis in three stages -- prepare, compute, install -- now or in the background.

mrLoadRet runs an analysis as one MATLAB function: it asks its questions, reads the time series
through viewGet, computes, installs the result in the view, redraws and saves, all in MATLAB's
only thread behind mrWaitBar. The port's drivers (analysis/coranal.py ``cor_anal``,
eventrelated.py ``event_related``, glm.py ``event_related_glm``, tsstats.py
``time_series_stats``) keep that call but run it as three stages (restructuring step 4,
notes/07_design_review.md; the convention is in notes/05_phase1_design.md):

* ``prepare(view, params, **options) -> job`` -- in the GUI thread, after the dialogs and the
  reconciliation of the params. Reads from the view everything the computation needs -- file
  paths, dimensions, junk frames, slice blocks, stim volumes, scan params, the group's name --
  into a :class:`Job` of plain data, and changes nothing: a job that is cancelled or fails leaves
  view and session as they were. Returns None when there is nothing to do (the driver then
  returns None, as it did when it gave up).
* ``compute(job, progress, cancelled) -> result`` -- in the calling thread for a script, in a
  worker thread for the GUI. Never touches ``mlr``, a view or Qt: it reads the files with the io
  functions itself. ``progress(fraction, text)`` reports; ``cancelled()`` is polled between slice
  blocks and compute raises :class:`Cancelled` when it returns True. What it would have said
  through mlr.disp / mlr.warn goes into ``job.messages`` and is said, in order, by whoever
  finishes the job (:meth:`Messages.replay`) -- in the GUI thread.
* ``install(view, result) -> value`` -- in the GUI thread: puts the view on the job's group (if
  the user moved to another one meanwhile), installs the analysis and its overlays, redraws and
  saves, as the drivers always did, and returns what the driver returns.

:func:`run_task` runs a prepared :class:`Task` to the end in the calling thread
(:func:`run_now`), so ``cor_anal(v, params)`` has the result, return value and side effects it
always had -- or hands it to a job runner: the drivers' ``runner=`` keyword, through which the
main window passes its own (gui/jobs.py). :class:`JobRunner` is that runner without Qt: one job
at a time, compute in a :class:`BackgroundJob` (a ``threading.Thread``), everything else --
progress bar with Cancel, messages, install, error reports -- in the thread that owns the runner,
to which the worker hands its notifications through ``post``.
"""

from __future__ import annotations

import functools
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

__all__ = ["Cancelled", "JobBusy", "Messages", "Job", "Task", "never_cancelled",
           "check_cancelled", "old_style_progress", "slice_blocks", "job_group_num", "run_now",
           "run_task", "BackgroundJob", "JobRunner", "is_background_job"]

log = logging.getLogger("mrpytools.jobs")


class Cancelled(Exception):
    """Raised by an analysis' compute stage when its ``cancelled()`` returns True."""


class JobBusy(RuntimeError):
    """A job runner was asked to start a job while another one runs (one at a time)."""


def never_cancelled() -> bool:
    """``cancelled`` of a computation nobody can cancel (a script's call)."""
    return False


def check_cancelled(cancelled):
    """Raise :class:`Cancelled` if ``cancelled()`` is true: what compute calls before each slice
    block."""
    if cancelled():
        raise Cancelled()


def _no_progress(fraction=None, text=None):
    pass


def old_style_progress(progress=None):
    """compute's ``progress(fraction, text)`` made from a driver's ``progress`` argument -- the
    old ``progress(text, fraction)`` callback, or ``mlr.progress`` (one mrWaitBar from the first
    call until fraction 1) when None, as the drivers always defaulted."""
    if progress is None:
        from .mlr import mlr
        progress = mlr.progress
    return lambda fraction, text: progress(text, fraction)


def slice_blocks(n_slices, n_at_a_time):
    """The drivers' loop over blocks of slices (``first = 1; while first <= nSlices ...``) as a
    list of 1-based inclusive ``(first, last)`` pairs, ``n_at_a_time`` slices each."""
    blocks, first = [], 1
    while first <= n_slices:
        last = min(n_slices, first + n_at_a_time - 1)
        blocks.append((first, last))
        first = last + 1
    return blocks


def job_group_num(v, group_name) -> int:
    """The number of the group an analysis' job is for: prepare reads that group's scans by it.
    The drivers used to switch the view to the group before computing, and viewSet raised for an
    unknown name; this raises the same error, before anything is computed."""
    from .view import view_get
    group_num = view_get(v, "groupNum", group_name)
    if group_num is None:
        from .viewget_analysis import MatlabError
        raise MatlabError(f"(viewSet) groupNum None out of range: [1 {view_get(v, 'nGroups')}]")
    return int(group_num)


class Messages:
    """What compute would have said through ``mlr.disp`` / ``mlr.warn``, kept in order for the
    thread that finishes the job to say (:meth:`replay`): compute may run off the GUI thread,
    where ``mlr.ui`` must not be used (a GUI may only touch its widgets from its own thread)."""

    def __init__(self):
        self.items: list = []

    def disp(self, msg):
        self.items.append(("disp", msg))

    def warn(self, msg):
        self.items.append(("warn", msg))

    def clear(self):
        self.items = []

    def replay(self):
        """Say everything kept, through mlr.disp / mlr.warn, and forget it."""
        from .mlr import mlr
        items, self.items = self.items, []
        for kind, msg in items:
            (mlr.warn if kind == "warn" else mlr.disp)(msg)


@dataclass(eq=False, kw_only=True)
class Job:
    """What an analysis' prepare stage hands its compute stage: plain data only -- paths,
    dimensions, slice blocks, parameters, copies of what install will need -- never the view.
    Each analysis subclasses it with its own fields; these two are common:

    * ``group_name``: the group the analysis is for; install puts the result there;
    * ``messages``: what compute had to say (:class:`Messages`)."""
    group_name: str
    messages: Messages = field(default_factory=Messages)


@dataclass(eq=False)
class Task:
    """One run of an analysis, from its prepared job to the installed result: what a driver hands
    :func:`run_task` (and so a job runner). ``name`` is the analysis' registry name ('corAnal'),
    ``view`` the view prepare read and install writes, ``job`` what prepare returned,
    ``compute`` / ``install`` the analysis' other two stages."""
    name: str
    view: Any
    job: Job
    compute: Callable
    install: Callable

    def _entry(self):
        from ..plugins.registry import menu_entry      # (the registry imports no analysis module)
        return menu_entry(self.name)

    @property
    def title(self) -> str:
        """The analysis' name in messages: its registry title ('Correlation analysis')."""
        entry = self._entry()
        return entry.title if entry is not None else self.name

    def done_text(self, value) -> Optional[str]:
        """The status-bar message after install returned ``value``: '<title> done'."""
        entry = self._entry()
        if entry is not None:
            return entry.done_text(value)
        return None if value is None else f"{self.title} done"


def run_now(task, progress=None):
    """compute, then install, in the calling thread -- what a script's call to a driver does.
    ``progress(fraction, text)`` gets compute's reports; nobody can cancel. compute's messages are
    said (through mlr) as soon as it returns, also when it raised. Returns install's value."""
    try:
        result = task.compute(task.job, progress or _no_progress, never_cancelled)
    finally:
        task.job.messages.replay()
    return task.install(task.view, result)


def run_task(task, runner=None, progress=None):
    """Run a prepared task: by ``runner`` if given (``runner.submit(task)``: the GUI's starts
    compute in a worker thread and returns the :class:`BackgroundJob` at once), otherwise to the
    end in this thread (:func:`run_now`)."""
    if runner is not None:
        return runner.submit(task)
    return run_now(task, progress)


def is_background_job(x) -> bool:
    """True for what a driver returns when a job runner took its computation: the job, which
    reports its own end (so no 'done' message yet)."""
    return isinstance(x, BackgroundJob)


# ==============================================================================================
# compute in a worker thread
# ==============================================================================================
class BackgroundJob:
    """The compute stage of one :class:`Task`, run in a worker thread (``threading.Thread``).

    Only compute runs in the worker. The job's owner -- a :class:`JobRunner`, in the GUI thread
    -- does everything else and learns what happened through ``notify(job, kind)``, which the
    worker calls *in the worker thread*: kind 'progress' after compute reported (at most every
    ``min_interval`` seconds, and always at fraction 1), and 'ended', once, when compute has
    returned, raised or been cancelled. ``notify`` must only hand the event over to the owner's
    thread; an exception it raises is logged and otherwise ignored.

    Read by the owner after 'ended': ``outcome`` -- 'finished' (``result`` holds compute's
    result), 'failed' (``error`` holds the exception, with its traceback) or 'cancelled'.
    ``progress`` is the latest ``(fraction, text)`` report."""

    def __init__(self, task, notify, *, min_interval=0.1):
        self.task = task
        self._notify = notify
        self._min_interval = float(min_interval)
        self._cancel = threading.Event()
        self._thread = None
        self._last_notice = float("-inf")
        self.progress = (None, None)
        self.outcome = None
        self.result = None
        self.error = None

    def __repr__(self):
        return f"<BackgroundJob {self.task.name} {self.outcome or 'running'}>"

    # -- the owner's side ---------------------------------------------------------------------
    def start(self):
        """Start the worker thread. Not a daemon thread: Python waits for it at exit, so it is
        never killed half-way (the window cancels it and waits when it closes)."""
        if self._thread is not None:
            raise RuntimeError("(BackgroundJob) a job is started once")
        self._thread = threading.Thread(target=self._work, name=f"mrpytools {self.task.name}")
        self._thread.start()
        return self

    def cancel(self):
        """Ask compute to stop; it does so before its next slice block. Safe from any thread."""
        self._cancel.set()

    @property
    def cancel_requested(self) -> bool:
        return self._cancel.is_set()

    @property
    def running(self) -> bool:
        """True while the worker thread is alive."""
        return self._thread is not None and self._thread.is_alive()

    def wait(self, timeout=None) -> bool:
        """Wait (at most ``timeout`` seconds) for the worker thread to end; True if it has."""
        if self._thread is None:
            return True
        self._thread.join(timeout)
        return not self._thread.is_alive()

    # -- the worker's side --------------------------------------------------------------------
    def _report(self, fraction=None, text=None):
        """compute's ``progress(fraction, text)`` (worker thread): kept for the owner to read."""
        old_fraction, old_text = self.progress
        self.progress = (old_fraction if fraction is None else float(fraction),
                         old_text if text is None else str(text))
        now = time.monotonic()
        if now - self._last_notice >= self._min_interval or (fraction is not None
                                                              and fraction >= 1):
            self._last_notice = now
            self._tell("progress")

    def _work(self):
        try:
            result = self.task.compute(self.task.job, self._report, self._cancel.is_set)
        except Cancelled:
            self.outcome = "cancelled"
        except BaseException as e:  # noqa: BLE001  (handed to the owner, which reports it)
            self.error, self.outcome = e, "failed"
        else:
            self.result, self.outcome = result, "finished"
        self._tell("ended")

    def _tell(self, kind):
        try:
            self._notify(self, kind)
        except BaseException:  # noqa: BLE001  (nobody to tell: the window is gone)
            log.debug("(BackgroundJob) could not deliver %r", kind, exc_info=True)


class JobRunner:
    """Runs analyses' compute stages in the background, one job at a time, and finishes them in
    the thread that owns the runner (the GUI thread): the progress bar with its Cancel button
    (``mlr.ui.progress``), compute's messages, install, the error report.

    ``post(fn)`` is called in the worker thread and must make ``fn()`` run in the owner's thread
    (gui/jobs.py: a Qt signal with a queued connection; tests: a queue the test drains).
    ``on_state(task, state, message)`` tells the owner about a job: 'started', 'cancelling',
    then one of 'finished' (installed), 'failed' (reported with report_error) or 'cancelled'
    (nothing installed); ``message`` is a status-bar line or None.

    A driver given this runner (``cor_anal(v, runner=r)``) calls :meth:`submit` after its prepare
    stage and returns the job at once."""

    def __init__(self, post, *, on_state=None, min_interval=0.1):
        self._post = post
        self._on_state = on_state
        self._min_interval = min_interval
        self.job = None              # the running BackgroundJob, until its end is handled
        self._bar = None
        self._closed = False

    @property
    def busy(self) -> bool:
        """True from :meth:`submit` until the job's end has been handled."""
        return self.job is not None

    def submit(self, task) -> BackgroundJob:
        """Start ``task``'s compute in a worker thread, with a progress bar that can cancel it.
        Returns the :class:`BackgroundJob`. :class:`JobBusy` while another job runs."""
        if self._closed:
            raise RuntimeError("(JobRunner) shut down: the window is closing")
        if self.job is not None:
            raise JobBusy(f"{self.job.task.title} is still running")
        from .mlr import mlr
        job = BackgroundJob(task, self._from_worker, min_interval=self._min_interval)
        bar = mlr.ui.progress(task.title, cancellable=True, background=True)
        bar.on_cancel(functools.partial(self._cancel_requested, job))
        self.job, self._bar = job, bar
        try:
            job.start()
        except BaseException:
            self.job = self._bar = None
            bar.close()
            raise
        self._state(task, "started", None)
        return job

    def cancel(self):
        """Cancel the running job, as its progress bar's Cancel button does."""
        if self._bar is not None:
            self._bar.cancel()

    def shutdown(self, timeout=None) -> bool:
        """The owner is going away (the window closes): cancel the running job, wait (at most
        ``timeout`` seconds) for its worker thread to end, and ignore whatever it still posts --
        nothing is installed. True if no worker is left running."""
        self._closed = True
        self._on_state = None
        job, bar = self.job, self._bar
        self.job = self._bar = None
        if bar is not None:
            bar.close()
        if job is None:
            return True
        job.cancel()
        done = job.wait(timeout)
        if not done:
            log.warning("(JobRunner) %s did not stop within %s s; its result will be discarded",
                        job.task.title, timeout)
        return done

    def stop(self, timeout=None) -> bool:
        """Cancel the running job and wait (at most ``timeout`` seconds) for its worker thread,
        as :meth:`shutdown` does, but keep the runner for later jobs: the window whose view the
        job computes for closes while the session's other windows stay open (Window > New
        Window). Nothing is installed; the job's end is told as 'cancelled' (the windows' QtUI
        shows its message in the window that goes on). True if no worker is left running (one
        that outlives the wait has its result discarded; gui/jobs.py keeps its runner alive)."""
        job, bar = self.job, self._bar
        if job is None:
            return True
        self.job = self._bar = None
        if bar is not None:
            bar.close()
        job.cancel()
        done = job.wait(timeout)
        if not done:
            log.warning("(JobRunner) %s did not stop within %s s; its result will be discarded",
                        job.task.title, timeout)
        self._state(job.task, "cancelled", f"{job.task.title} cancelled")
        return done

    # -- hooks for a GUI ----------------------------------------------------------------------
    def _can_end(self) -> bool:
        """Whether a job's end can be handled now (gui/jobs.py: not while a modal dialog runs its
        own event loop, in which another command waits half-way for an answer)."""
        return True

    def _end_later(self, fn):
        """Call ``fn`` (in the owner's thread) a little later, when :meth:`_can_end` said no."""
        raise NotImplementedError

    # -- internals ----------------------------------------------------------------------------
    def _from_worker(self, job, kind):
        """BackgroundJob's notify, called in the worker thread: hand the event to the owner."""
        self._post(functools.partial(self._event, job, kind))

    def _cancel_requested(self, job):
        """The progress bar's Cancel (owner's thread)."""
        if job is self.job and not job.cancel_requested:
            job.cancel()
            self._state(job.task, "cancelling", f"Cancelling {job.task.title} ...")

    def _event(self, job, kind):
        """In the owner's thread: what the worker reported."""
        if self._closed or job is not self.job:
            return                       # shut down meanwhile, or a stale job: nothing to do
        try:
            if kind == "progress":
                if not job.cancel_requested:
                    fraction, text = job.progress
                    self._bar.update(fraction, text)
            elif kind == "ended":
                if not self._can_end():
                    self._end_later(functools.partial(self._event, job, kind))
                    return
                self._end(job)
        except Exception as e:  # noqa: BLE001  (never raise into the event loop)
            from .ui import report_error
            report_error(e, f"({job.task.name} job)")

    def _end(self, job):
        task, bar = job.task, self._bar
        self.job = self._bar = None
        if bar is not None:
            bar.close()
        title = task.title
        outcome = job.outcome
        if outcome == "finished" and job.cancel_requested:
            outcome = "cancelled"      # Cancel pressed after compute's last poll: still nothing
        message = None
        from .mlr import mlr
        from .ui import report_error
        try:
            if outcome == "cancelled":
                task.job.messages.clear()
                mlr.disp(f"{task.name} cancelled")
                message = f"{title} cancelled"
            elif outcome == "failed":
                task.job.messages.replay()
                report_error(job.error, title=title)
            else:
                task.job.messages.replay()
                message = task.done_text(task.install(task.view, job.result))
        except Exception as e:  # noqa: BLE001  (install failed: mrErrorDlg)
            outcome, message = "failed", None
            report_error(e, title=title)
        self._state(task, outcome, message)

    def _state(self, task, state, message):
        if self._on_state is None:
            return
        try:
            self._on_state(task, state, message)
        except Exception as e:  # noqa: BLE001
            from .ui import report_error
            report_error(e, f"({task.name} job: {state})")
