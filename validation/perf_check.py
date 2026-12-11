"""Time the display pipeline on a real session, so the performance work is driven by numbers.

    python validation/perf_check.py <session>           # render pipeline only (no Qt)
    python validation/perf_check.py <session> --gui     # also time the window's refresh()

(``<session>``: a session folder, e.g. the example session -- README.md, "Where the tests find
the data".)

For every base in the restored session (or only the ones named with ``--base``) it reports the
median wall time of ``refresh_display`` and of its stages: the base slice/surface, the overlay
resampling (``interp3``, with the number of interpolated points), the rest of the overlay stage
(colour mapping and alpha -- the part a clip change really needs), and the ROI contours. It also
times ``viewGet baseSurface`` on its own, because it rebuilds the vertex array on every call.

Nothing is modified: the session is opened read-only and no file is written.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import numpy as np  # noqa: E402

BASE_TYPES = {0: "volume", 1: "flat", 2: "surface"}


class Timer:
    """Accumulates the time and call count of the functions it patches."""

    def __init__(self):
        self.total = {}
        self.calls = {}
        self.points = 0

    def _wrap(self, name, fn, count_points=False):
        def wrapped(*a, **k):
            t0 = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                self.total[name] = self.total.get(name, 0.0) + time.perf_counter() - t0
                self.calls[name] = self.calls.get(name, 0) + 1
                if count_points and len(a) > 1:
                    self.points += int(np.size(a[1]))
        return wrapped

    @contextlib.contextmanager
    def patch(self, targets):
        """``targets``: list of (label, module, attribute, count_points)."""
        import importlib
        saved = []
        for label, modname, attr, cp in targets:
            mod = importlib.import_module(modname)
            orig = getattr(mod, attr)
            saved.append((mod, attr, orig))
            setattr(mod, attr, self._wrap(label, orig, cp))
        try:
            yield self
        finally:
            for mod, attr, orig in saved:
                setattr(mod, attr, orig)

    def reset(self):
        self.total, self.calls, self.points = {}, {}, 0


TARGETS = [("base", "mrpytools.render.display", "compute_base", False),
           ("overlay (all)", "mrpytools.render.display", "compute_overlay", False),
           ("  resample interp3", "mrpytools.render.overlay", "interp3", True),
           ("  resample interp2", "mrpytools.render.overlay", "interp2", True),
           ("rois", "mrpytools.render.rois", "roi_display", False)]


def _ms(x):
    return f"{1000 * x:8.1f} ms"


def time_base(v, base_num, repeats):
    from mrpytools.core.view import view_get, view_set
    from mrpytools.render.display import refresh_display
    view_set(v, "curBase", base_num)
    name = view_get(v, "baseName", base_num)
    btype = int(view_get(v, "baseType", base_num))
    print(f"\n=== base {base_num}: {name}  ({BASE_TYPES.get(btype, btype)}) ===")
    try:
        refresh_display(v)                                   # warm up (first call loads data)
    except Exception as e:  # noqa: BLE001
        print(f"  refresh_display failed: {type(e).__name__}: {e}")
        return
    timer = Timer()
    totals, per_stage, points, calls = [], {}, {}, {}
    with timer.patch(TARGETS):
        for _ in range(repeats):
            timer.reset()
            t0 = time.perf_counter()
            refresh_display(v)
            totals.append(time.perf_counter() - t0)
            # every stage is timed per iteration and reported as its own median, so the parts
            # stay comparable with the whole (one slow run used to make a stage exceed the total)
            for label, t in timer.total.items():
                per_stage.setdefault(label, []).append(t)
            resample = sum(t for lab, t in timer.total.items() if "resample" in lab)
            per_stage.setdefault("  colour/alpha (rest)", []).append(
                timer.total.get("overlay (all)", 0) - resample)
            points, calls = dict(points, **{"n": timer.points}), dict(timer.calls)
    med = {k: statistics.median(ts) for k, ts in per_stage.items()}
    print(f"  refresh_display        {_ms(statistics.median(totals))}   (median of {repeats})")
    for label, _, _, _ in TARGETS:
        if label in med:
            extra = ""
            if "resample" in label and points.get("n"):
                extra = f"   {points['n']:,} points, {calls.get(label, 0)} calls"
            print(f"  {label:22s} {_ms(med[label])}{extra}")
    print(f"  {'  colour/alpha (rest)':22s} {_ms(med['  colour/alpha (rest)'])}"
          "   <- the only part a clip change needs")
    accounted = sum(med[k] for k in ("base", "overlay (all)", "rois") if k in med)
    print(f"  {'(stages add up to)':22s} {_ms(accounted)}")
    if btype == 2:
        _time_surface_getter(v, base_num)


def _time_surface_getter(v, base_num, repeats=10):
    from mrpytools.core.view import view_get
    t = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        surf = view_get(v, "baseSurface", base_num)
        t.append(time.perf_counter() - t0)
    nv = 0 if surf is None or surf.vtcs is None else np.shape(surf.vtcs)[0]
    print(f"  viewGet baseSurface    {_ms(statistics.median(t))}   {nv:,} vertices "
          "(rebuilt on every refresh)")
    cm = view_get(v, "baseCoordMap", base_num)
    if cm is not None and "coords" in cm and cm.coords is not None:
        print(f"  baseCoordMap.coords shape {np.shape(cm.coords)}  "
              f"(the depth axis multiplies the resampling cost)")


def time_gui(repeats):
    """Time the window's own refresh(), and show what a rotate/tilt step currently costs."""
    from PySide6 import QtWidgets
    from mrpytools.core.view import view_get, view_set
    from mrpytools.gui.mainwindow import MainWindow
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    win = MainWindow(read_only=True)
    win.show()
    win.open_view()
    app.processEvents()
    v = win.v
    names = view_get(v, "baseNames") or []
    surf = next((i + 1 for i, _ in enumerate(names) if int(view_get(v, "baseType", i + 1)) == 2), None)
    if surf is not None:                       # rotate/tilt only matter for a surface
        view_set(v, "curBase", surf)
    btype = int(view_get(v, "baseType"))
    print(f"\n=== window refresh ({BASE_TYPES.get(btype, btype)} base) ===")
    win.refresh()
    t = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        win.refresh()
        app.processEvents()
        t.append(time.perf_counter() - t0)
    print(f"  win.refresh()          {_ms(statistics.median(t))}   (median of {repeats})")
    if btype == 2:
        t = []
        for i in range(repeats):
            t0 = time.perf_counter()
            win.rotateSE.committed.emit(float((i * 15) % 360), False)
            app.processEvents()
            t.append(time.perf_counter() - t0)
        print(f"  rotate (camera only)   {_ms(statistics.median(t))}   <- was a full redraw before")
    win.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", help="session directory (with mrSession.mat)")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--base", type=int, nargs="*", help="base numbers to time (default: one of each type)")
    ap.add_argument("--gui", action="store_true", help="also build the window and time its refresh()")
    args = ap.parse_args()

    from mrpytools.core.lastview import mr_open_window
    from mrpytools.core.mlr import mlr, open_session
    from mrpytools.core.view import view_get
    session = os.path.expanduser(args.session)
    open_session(session)
    mlr.warn = lambda m: None
    v = mr_open_window()
    if v is None:
        print("could not open the session")
        return 1
    n = int(view_get(v, "numBase") or 0)
    print(f"session {session}: {n} bases, group {view_get(v, 'groupName')}, "
          f"analysis {view_get(v, 'analysisName') or 'none'}, "
          f"{len(np.ravel(view_get(v, 'currentOverlay') or []))} overlay(s) shown, "
          f"{int(view_get(v, 'numberOfROIs') or 0)} ROI(s)")
    if args.base:
        bases = args.base
    else:                                   # one of each type, the current base first
        bases, seen = [], set()
        order = [int(view_get(v, "curBase") or 1)] + list(range(1, n + 1))
        for b in order:
            t = int(view_get(v, "baseType", b))
            if b not in bases and t not in seen:
                bases.append(b)
                seen.add(t)
    for b in bases:
        time_base(v, b, args.repeats)
    if args.gui:
        time_gui(args.repeats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
