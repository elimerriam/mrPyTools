"""The main window's job runner: an analysis' compute stage in a background thread, with Qt
carrying the worker's news to the GUI thread (restructuring step 4). core/jobs.py has the
stages, :class:`~mrpytools.core.jobs.BackgroundJob` and the Qt-free
:class:`~mrpytools.core.jobs.JobRunner` that this subclasses; this module adds only the delivery.

Threading model, kept deliberately small:

* compute runs in a ``threading.Thread`` (BackgroundJob); numpy releases the GIL in its linear
  algebra, FFTs and reductions and the file reads release it too, so the window stays responsive.
* The worker's one Qt call is :meth:`_Poster.post`: it emits a signal that is connected with an
  explicit ``QueuedConnection`` to a ``@Slot`` of a QObject living in the GUI thread, so the slot
  -- and everything it calls: the progress dialog, install, the error dialog -- runs in the GUI
  thread's event loop. The signal carries a Python callable (``Signal(object)``).
* That QObject has no parent, so only Python references keep it alive: the window's (through
  this runner) and, while the worker runs, the worker's (through the job's notify). The window
  cancels a running job and waits for its worker when it closes; a worker that outlives the wait
  leaves its runner in :data:`_ORPHANS`. So no signal is ever emitted on a deleted object, and the
  QObject is never destroyed by the worker thread.
* A job's end is handled only while no modal dialog runs its own event loop
  (``QApplication.activeModalWidget()`` is None) and the window's ``can_end()`` agrees -- no
  command half-way, no point picking in its local event loop (MainWindow.pick_points) -- retried
  every 250 ms, so install never changes the view under a command that is waiting half-way for
  an answer or for the user's clicks.

Why not QThreadPool/QRunnable: a QRunnable is not a QObject, so it would need a QObject for its
signals anyway; Qt would own the runnable's lifetime and run it on reused pool threads that the
application waits for when it quits; and the Qt-free core, which tests/test_jobs.py runs with
plain threads, would no longer be the code the GUI runs. A plain thread is joined explicitly.
"""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from ..core.jobs import JobRunner

__all__ = ["QtJobRunner"]

_RETRY_MS = 250            # a job's end, deferred while a modal dialog is open, is retried this often
_ORPHANS: list = []        # runners whose worker outlived the window's wait (module docstring)


class _Poster(QtCore.QObject):
    """Runs callables in the GUI thread; :meth:`post` may be called from any thread. Create it
    in the GUI thread (its thread affinity decides where the slot runs)."""

    _posted = QtCore.Signal(object)

    def __init__(self):
        super().__init__()           # no parent: see the module docstring
        self._posted.connect(self._run, QtCore.Qt.ConnectionType.QueuedConnection)

    def post(self, fn):
        """Any thread: queue ``fn()`` for the GUI thread. Emitting is thread-safe; through the
        queued connection Qt only posts an event to this object's thread."""
        self._posted.emit(fn)

    @QtCore.Slot(object)
    def _run(self, fn):
        fn()


class QtJobRunner(JobRunner):
    """core/jobs.py's JobRunner delivering through Qt; one per main window, created in the GUI
    thread. ``on_state(task, state, message)`` as there; ``can_end()``: the window's say on
    whether a job's end may be handled now (besides no modal dialog being open)."""

    def __init__(self, on_state=None, can_end=None):
        self._poster = _Poster()
        self._window_can_end = can_end
        super().__init__(self._poster.post, on_state=on_state)

    def _can_end(self):
        if QtWidgets.QApplication.activeModalWidget() is not None:
            return False
        return self._window_can_end is None or bool(self._window_can_end())

    def _end_later(self, fn):
        QtCore.QTimer.singleShot(_RETRY_MS, self._poster, fn)

    def shutdown(self, timeout=None):
        done = super().shutdown(timeout)
        if not done:
            _ORPHANS.append(self)
        return done
