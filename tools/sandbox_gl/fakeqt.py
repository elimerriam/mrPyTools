"""A permissive fake PySide6 for the Claude sandbox, on top of fakegl.py: enough to import
``mrpytools.gui.mainwindow`` there and to call the window's methods on a bare ``MainWindow``.

Made in the session that gave the polygon tool its handles (2026-12-19): the GUI cannot run in the
sandbox, but the Python logic of the window's code can -- with a real, offscreen ``ImageView``
(fakegl.py: vispy on Mesa) and every Qt name a dummy. ``install()`` replaces fakegl's small fake
PySide6 by one whose modules answer any name with a dummy class: instantiating it, calling
anything on an instance and reading any attribute work and return dummies (calls are recorded in
``LOG``); ``QtCore.Signal`` is a working signal shared by the instances of a class (one widget of
each class is enough here), ``QtCore.QTimer`` is fakegl's (``fakegl.process_timers()`` fires
them), a ``QStackedLayout`` keeps its pages.

It checks the logic -- what a method does with the tool, the view and the image view -- never Qt:
events' delivery, focus, styles and layouts run only on a computer with a display (the GUI tests).

    import fakeqt                      # (this folder on sys.path; imports fakegl first)
    fakeqt.install()
    MW = fakeqt.load("mainwindow")     # mrpytools.gui.mainwindow, with the fakes
    w = MW.MainWindow.__new__(MW.MainWindow)     # bare: no __init__, set what the method reads

example_roi_tool.py drives the ROI polygon tool that way:
``timeout 170 xvfb-run -a python3 -I -B tools/sandbox_gl/example_roi_tool.py``.
"""
import importlib
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fakegl  # noqa: E402,F401   (the GL context, vispy on osmesa, src on sys.path)

#: (class name, method name, arguments) of every call made on a dummy instance
LOG = []


class _Meta(type):
    """Any attribute of a dummy class is another dummy class (enums: Qt.CursorShape.CrossCursor),
    kept, so that two reads give the same object."""

    def __getattr__(cls, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        sub = _Meta(name, (Any,), {"_qname": getattr(cls, "_qname", "?") + "." + name})
        type.__setattr__(cls, name, sub)
        return sub

    def __or__(cls, other):
        return cls

    __ror__ = __and__ = __rand__ = __or__

    def __invert__(cls):
        return cls

    def __bool__(cls):
        return False

    def __repr__(cls):
        return getattr(cls, "_qname", cls.__name__)


class Any(metaclass=_Meta):
    """A dummy Qt object: constructed with anything, any method callable, falsy, empty."""

    _qname = "Qt"

    def __init__(self, *a, **k):
        pass

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)

        def call(*a, **k):
            LOG.append((type(self).__name__, name, a))
            return Any()
        call.connect = call.emit = call.disconnect = lambda *a, **k: None      # a signal read as an attribute
        return call

    def __call__(self, *a, **k):
        if len(a) == 1 and callable(a[0]) and not k:
            return a[0]                               # used as a decorator
        return Any()

    def __and__(self, other):
        return Any()

    __rand__ = __or__ = __ror__ = __and__

    def __invert__(self):
        return Any()

    def __bool__(self):
        return False

    def __iter__(self):
        return iter(())

    def __int__(self):
        return 0

    def __float__(self):
        return 0.0

    def __index__(self):
        return 0

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        sub = _Meta(name, (Any,), {"_qname": self.__name__.split(".")[-1] + "." + name})
        setattr(self, name, sub)
        return sub


class Signal:
    """A class-level signal: connect / emit, shared by the instances of the class."""

    def __init__(self, *a, **k):
        self._slots = []

    def connect(self, f):
        self._slots.append(f)

    def disconnect(self, *a):
        self._slots.clear()

    def emit(self, *a):
        for f in list(self._slots):
            f(*a)


def install():
    """Put the permissive fake PySide6 in place (fakegl's QTimer kept). Returns the package."""
    old = sys.modules["PySide6"]
    pkg = FakeModule("PySide6")
    pkg.__path__ = []
    mods = {}
    for sub in ("QtCore", "QtGui", "QtWidgets", "QtPrintSupport", "QtSvg", "QtOpenGLWidgets", "QtOpenGL",
                "QtSvgWidgets", "QtTest"):
        m = FakeModule("PySide6." + sub)
        mods[sub] = m
        setattr(pkg, sub, m)
        sys.modules["PySide6." + sub] = m
    sys.modules["PySide6"] = pkg
    core, widgets = mods["QtCore"], mods["QtWidgets"]
    core.Signal = Signal
    core.Slot = lambda *a, **k: (lambda f: f)
    core.QObject = Any
    core.QTimer = old.QtCore.QTimer

    class QWidget(Any):
        def window(self):
            return types.SimpleNamespace(windowTitle=lambda: "mrLoadRet")
    widgets.QWidget = QWidget

    class QStackedLayout(Any):
        def __init__(self, *a):
            self._w, self._cur = [], 0

        def addWidget(self, w):
            self._w.append(w)

        def setCurrentIndex(self, i):
            self._cur = i

        def setCurrentWidget(self, w):
            self._cur = self._w.index(w)

        def currentWidget(self):
            return self._w[self._cur]

        def currentIndex(self):
            return self._cur
    widgets.QStackedLayout = QStackedLayout
    return pkg


def load(name):
    """``mrpytools.gui.<name>`` imported with the fakes in place (call :func:`install` first)."""
    return importlib.import_module("mrpytools.gui." + name)
