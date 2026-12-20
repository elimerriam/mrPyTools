"""Draw mrPyTools' vispy scenes for real in the Claude sandbox (no Qt, no display there).

Made by a session-9 review (2026-11-28) to check gui/sceneview.py without the Mac: vispy 0.17 is
imported from the repository's .venv (the Mac venv: its pure-Python parts run on the sandbox's
Python; the one compiled module vispy needs for text is stubbed), its 'osmesa' app backend is
given an OpenGL context made with GLX pbuffers on Xvfb (Mesa's llvmpipe: OpenGL 4.5), and a fake
PySide6 -- just enough to import gui/sceneview.py and gui/multiview.py -- stands in for Qt. So a
SceneDrawer draws into an offscreen canvas whose pixels ``canvas.render()`` returns, and
``rec.py`` records what reaches the GPU (uploads, shader programs). Qt widgets, events and the
main window do NOT run here: this checks rendering and the drawer's logic, not the GUI.

    timeout 170 xvfb-run -a python3 -I -B tools/sandbox_gl/example_render.py

(from the repository; needs the Mac's .venv in the repository and Xvfb + Mesa in the sandbox).
In a script: put this folder on sys.path, ``import fakegl`` first, then
``sv = fakegl.load_gui_module('sceneview')``; ``fakegl.process_timers()`` fires the fake
QTimers (deferred redraws); ``fakegl.FakeEvent`` makes the mouse/key events
``SceneDrawer.handle_event`` reads.
"""
import ctypes, ctypes.util, glob, os, sys, types, time
os.environ["OSMESA_LIBRARY"] = "libGL.so.1"
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(os.path.dirname(_HERE))
# vispy from the repository's .venv (pure Python), its compiled text helper stubbed
_SITE = sorted(glob.glob(os.path.join(_REPO, ".venv", "lib", "python3*", "site-packages")))
if not _SITE:
    raise RuntimeError(f"(fakegl) no .venv in {_REPO}: vispy is taken from the Mac's venv")
sys.path.append(_SITE[-1])
_sdf = types.ModuleType("vispy.visuals.text._sdf_cpu")


def _calc_distance_field(*a, **k):
    raise RuntimeError("(fakegl) text rendering is not available in the sandbox")


_sdf._calc_distance_field = _calc_distance_field
sys.modules["vispy.visuals.text._sdf_cpu"] = _sdf

_x11 = ctypes.cdll.LoadLibrary(ctypes.util.find_library("X11"))
_gl = ctypes.cdll.LoadLibrary(ctypes.util.find_library("GL"))
_x11.XOpenDisplay.restype = ctypes.c_void_p
_x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
_x11.XDefaultScreen.argtypes = [ctypes.c_void_p]
_gl.glXChooseFBConfig.restype = ctypes.POINTER(ctypes.c_void_p)
_gl.glXChooseFBConfig.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                                  ctypes.POINTER(ctypes.c_int)]
_gl.glXCreateNewContext.restype = ctypes.c_void_p
_gl.glXCreateNewContext.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                    ctypes.c_int]
_gl.glXCreatePbuffer.restype = ctypes.c_ulong
_gl.glXCreatePbuffer.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
_gl.glXMakeContextCurrent.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p]
_DPY = _x11.XOpenDisplay(None)
_SCR = _x11.XDefaultScreen(_DPY)
_attrs = (ctypes.c_int * 19)(0x8010, 0x4, 0x8011, 0x1, 8, 8, 9, 8, 10, 8, 11, 8, 12, 24, 13, 8, 0, 0, 0)
_n = ctypes.c_int(0)
_CFG = _gl.glXChooseFBConfig(_DPY, _SCR, _attrs, ctypes.byref(_n))[0]
_SHARED = [None]


class _Ctx:
    def __init__(self):
        self.ctx = _gl.glXCreateNewContext(_DPY, _CFG, 0x8014, _SHARED[0], 1)
        if _SHARED[0] is None:
            _SHARED[0] = self.ctx
        self.pb = {}


def OSMesaCreateContext():
    return _Ctx()


def OSMesaDestroyContext(ctx):
    pass


def allocate_pixels_buffer(w, h):
    return (int(w), int(h))


def OSMesaMakeCurrent(ctx, pixels, w, h):
    key = (int(w), int(h))
    if key not in ctx.pb:
        pattrs = (ctypes.c_int * 5)(0x8041, key[0], 0x8040, key[1], 0)
        ctx.pb[key] = _gl.glXCreatePbuffer(_DPY, _CFG, pattrs)
    return _gl.glXMakeContextCurrent(_DPY, ctx.pb[key], ctx.pb[key], ctx.ctx)


osm = types.ModuleType("vispy.ext.osmesa")
for _k in ("OSMesaCreateContext", "OSMesaDestroyContext", "allocate_pixels_buffer", "OSMesaMakeCurrent"):
    setattr(osm, _k, globals()[_k])
sys.modules["vispy.ext.osmesa"] = osm

# ---- a fake PySide6 -------------------------------------------------------------------------
class _Enum:
    def __init__(self, prefix):
        self._p = prefix
    def __getattr__(self, name):
        v = _Flag(self._p + "." + name)
        setattr(self, name, v)
        return v

_BITS = {}
class _Flag(int):
    def __new__(cls, name):
        if name not in _BITS:
            _BITS[name] = 1 << len(_BITS)
        o = int.__new__(cls, _BITS[name])
        o.name = name
        return o
    def __repr__(self):
        return self.name


class _Signal:
    def __init__(self):
        self._slots = []
    def connect(self, f):
        self._slots.append(f)
    def emit(self, *a):
        for f in list(self._slots):
            f(*a)


PENDING_TIMERS = []


class QTimer:
    def __init__(self, parent=None):
        self.timeout = _Signal()
        self._single = False
        self._interval = 0
        self._active = False
    def setSingleShot(self, s):
        self._single = bool(s)
    def setInterval(self, ms):
        self._interval = ms
    def start(self, ms=None):
        if ms is not None:
            self._interval = ms
        self._active = True
        if self not in PENDING_TIMERS:
            PENDING_TIMERS.append(self)
    def stop(self):
        self._active = False
        if self in PENDING_TIMERS:
            PENDING_TIMERS.remove(self)
    def isActive(self):
        return self._active
    def fire(self):
        if self._active:
            self._active = False
            if self in PENDING_TIMERS:
                PENDING_TIMERS.remove(self)
            self.timeout.emit()
    @staticmethod
    def singleShot(ms, fn):
        t = QTimer()
        t.timeout.connect(fn)
        t.setSingleShot(True)
        t.start(ms)


def process_timers(rounds=5):
    for _ in range(rounds):
        for t in list(PENDING_TIMERS):
            t.fire()


class _Qt:
    Key = _Enum("Key")
    KeyboardModifier = _Enum("KeyboardModifier")
    MouseButton = _Enum("MouseButton")
    FocusPolicy = _Enum("FocusPolicy")
    AlignmentFlag = _Enum("AlignmentFlag")
    WidgetAttribute = _Enum("WidgetAttribute")
    FocusReason = _Enum("FocusReason")


class _QEvent:
    Type = _Enum("Type")


QtCore = types.ModuleType("PySide6.QtCore")
QtCore.Qt = _Qt
QtCore.QTimer = QTimer
QtCore.QEvent = _QEvent
QtCore.Signal = lambda *a, **k: _Signal()
QtCore.QObject = object
QtWidgets = types.ModuleType("PySide6.QtWidgets")
class QWidget:
    def __init__(self, parent=None):
        pass
QtWidgets.QWidget = QWidget
QtWidgets.QMainWindow = QWidget
pyside = types.ModuleType("PySide6")
pyside.QtCore, pyside.QtWidgets = QtCore, QtWidgets
sys.modules["PySide6"] = pyside
sys.modules["PySide6.QtCore"] = QtCore
sys.modules["PySide6.QtWidgets"] = QtWidgets

import vispy  # noqa: E402
vispy.use(app="osmesa")
_real_use = vispy.use
vispy.use = lambda *a, **k: None          # (sceneview calls vispy.use(app='pyside6'))

sys.path.insert(0, os.path.join(_REPO, "src"))


def load_gui_module(name):
    """mrpytools.gui.<name> with the fakes above."""
    import importlib
    return importlib.import_module("mrpytools.gui." + name)


class FakeEvent:
    """A Qt mouse/key event as handle_event reads it."""
    def __init__(self, type_, x=0.0, y=0.0, button=None, buttons=0, modifiers=0, key=None,
                 text="", auto=False):
        self._t, self._x, self._y = type_, x, y
        self._button, self._buttons, self._mods = button, buttons, modifiers
        self._key, self._text, self._auto = key, text, auto
    def type(self):
        return self._t
    def position(self):
        class P:
            def __init__(s, x, y): s._x, s._y = x, y
            def x(s): return s._x
            def y(s): return s._y
        return P(self._x, self._y)
    def button(self):
        return self._button
    def buttons(self):
        return self._buttons
    def modifiers(self):
        return self._mods
    def key(self):
        return self._key
    def text(self):
        return self._text
    def isAutoRepeat(self):
        return self._auto


class QVBoxLayout:
    def __init__(self, parent=None):
        pass
    def setContentsMargins(self, *a):
        pass
    def addWidget(self, *a):
        pass
    def addLayout(self, *a):
        pass
QtWidgets.QVBoxLayout = QVBoxLayout
QWidget.window = lambda self: types.SimpleNamespace(windowTitle=lambda: "mrLoadRet")
from vispy.app.backends import _osmesa as _osm_backend  # noqa: E402
for _name in ("setMouseTracking", "installEventFilter", "setFocusPolicy"):
    setattr(_osm_backend.CanvasBackend, _name, lambda self, *a: None)
