"""docs/mr_disp_overlay.md -- the user guide of mr_disp_overlay -- against the code it describes.

* Every recipe of the guide runs unchanged after the quick start and exactly the recipes its
  "Needs:" line names, in a namespace of its own -- as typed into a fresh IPython: a missing
  dependency fails --, on the synthetic session of tutorials 4 and 5 (tests/_tutorial_data.py
  EventRelatedSubject(late=True), made by tests/test_tutorials.py ``_glm_session`` in a scratch
  HOME -- '~' in the guide is that HOME --, with the session anatomy Anatomy/anat_t1.nii added).
  IPython is a fake shell that has no event loop at first, so that the first call turns "Qt's"
  on as it does in IPython. The window is a fake GUI backend (analysis/dispoverlay.py
  ``_gui_backend``) that opens as mrOpenWindow does (core/lastview.py ``mr_open_window``:
  mrLastView.mat restored, else the first Anatomy/*.img) and closes as gui/mainwindow.py does: the
  last window, or File > Quit, is mrQuit -- mrLastView.mat saved unless the session is read-only,
  the session closed --, one of several goes alone and saves nothing. What the guide asks the
  user to do (close the window before the saving recipe) is done where it says.
* The maps against the truth: the tSNR of the region of intensity 120 against its distribution
  for white noise of SD 0.8 (the chi distribution); the correlation map's strongest voxels are the
  responding ones, the spread of r of the voxels without a response against the one computed from
  the processing (Var(r) ~ m'Cm / (|m|^2 tr C), C the processed noise's covariance), and for noise
  correlated over frames the ratio computed that way against a simulation; the conditions'
  estimates and their difference against the noise-free series through concatTSeries' processing
  (tests/test_tutorials.py ``_glm_truth`` / ``_glm_expect``), the biases the guide states computed
  noise-free -- with the default processing and with 'Detrend only' (the design written out from
  makeglm.m, checked against make_glm). Every number the guide quotes is recomputed.
* The terminal command's lines run (cli.main): the window forms with a stand-in for gui/show.py,
  the --save-name form for real in the scratch session; every prefix of each line that parses is
  read-only or saves (a command cut at a space never opens a writable window).
* The figure is written with vispy.io.write_png: the venv's (his Mac: a real PNG, its size read
  from its header), else the repository's .venv's (pure Python, as tools/sandbox_gl takes it),
  else a stand-in.
* What the guide names exists: the messages it quotes (the package's string constants), the menu
  items, the option names (dispoverlay.OPTIONS, KEYWORD_ALIASES), the command's flags (its parser),
  the colormaps it names (dispoverlay._GRAYS_THEN_COLOURS), the functions; its in-page links lead
  to headings; its shell commands pass the tutorials' lint; README.md, docs/tutorials/README.md
  and mr_disp_overlay's help link it.
"""

import argparse
import contextlib
import glob
import inspect
import io
import math
import os
import re
import shlex
import shutil
import struct
import subprocess
import sys
import types
import warnings

import numpy as np
import pytest

import test_tutorials as T
from _tutorial_data import (ER_ACTIVE, ER_NOISE, ER_UNIFORM, LATE_ACTIVE, LATE_UNIFORM, er_box,
                            write)
from mrpytools import cli
from mrpytools.analysis import dispoverlay as D
from mrpytools.core import mlr as mlr_module
from mrpytools.core.lastview import mr_open_window, mr_save_view
from mrpytools.core.mlr import ReadOnlySessionError, close_session, mlr, mr_globals, open_session
from mrpytools.core.ui import reset_logging
from mrpytools.core.view import delete_view, new_view, view_get, view_set
from mrpytools.io import matfile, nifti
from mrpytools.io.matfile import as_list
from mrpytools.mlab import as_cell_items

GUIDE = os.path.join(T.REPO, "docs", "mr_disp_overlay.md")
README = os.path.join(T.REPO, "README.md")
SESSION = "~/data/s012320261211"            # (tutorials 4-5's session: test_tutorials.ER_HOME)

#: the quick start's heading, and the recipes', as their in-page links name them
QUICK_START = "quick-start-a-temporal-snr-map-in-ipython"
TSNR = "temporal-snr-of-every-run-a-map-per-scan"
CORR = "correlation-with-the-stimulus-model-a-signed-map"
COND = "a-difference-between-two-conditions-several-overlays-for-one-scan"
ERANAL = "into-an-existing-analysis-such-as-eranal"
SAVE = "saving-without-showing-and-loading-it-later"
EXPORT = "maps-made-by-other-programs-mrpytools-disp-overlay"
PICTURE = "a-picture-for-a-figure"
RECIPES = (TSNR, CORR, COND, ERANAL, SAVE, EXPORT, PICTURE)
#: the blocks outside the quick start and the recipes: "Before you start"'s reopening (exactly
#: these lines), the plain script, MATLAB's option strings
REOPEN = 'open_session("~/data/s012320261211", read_only=True)\nv = new_view()'
SCRIPT = '"""tsnr_all_runs.py:'
STRINGS = '"overlayName=tSNR_strings"'

#: the shell commands the guide adds to the tutorials' (pip install, ipython, python ...)
_EXTRA_COMMANDS = {"pip", "ipython", "python"}
#: the install check, the one shell line with quotes (harmless cut anywhere: 'python', 'python
#: -c' -- a usage error --, or an unbalanced quote the shell refuses)
_IMPORT_CHECK = 'python -c "import PySide6, vispy"'

#: (the fixture of tests/test_tutorials.py: a scratch HOME, '~' in the guide)
scratch_home = T.scratch_home


@pytest.fixture(autouse=True)
def _mlr_reset_afterwards():
    """The session and views a test left open -- also when it failed half-way -- go with it."""
    yield
    mlr.reset()


# ----------------------------------------------------------------------------------------------
# the guide: its blocks, sections and recipes
# ----------------------------------------------------------------------------------------------
def _guide():
    return T._read(GUIDE)


def _python_blocks():
    return [(code, n) for lang, code, n in T._blocks(_guide()) if lang == "python"]


def _block(marker):
    found = [(code, n) for code, n in _python_blocks() if marker in code]
    assert len(found) == 1, f"{len(found)} Python blocks of the guide hold {marker!r}"
    return found[0]


def _exec(block, namespace):
    code, n = block
    exec(compile(code, f"{GUIDE}:{n}", "exec"), namespace)


def _slug(heading):
    """The anchor of a heading, as GitHub makes it (the guide's in-page links)."""
    return re.sub(r"[^\w\- ]", "", heading.replace("`", "").lower()).replace(" ", "-")


def _sections(text):
    """The guide's '## ' and '### ' sections, in order: (slug, heading, level, body)."""
    parts = re.split(r"(?m)^(#{2,3}) (.*)$", text)
    return [(_slug(parts[i + 1].strip()), parts[i + 1].strip(), len(parts[i]), parts[i + 2])
            for i in range(1, len(parts), 3)]


def _section_blocks(body):
    """The guide's Python blocks (code, line) that lie in ``body``."""
    return [(code, n) for code, n in _python_blocks() if f"```python\n{code}\n```" in body]


def _recipes():
    """slug -> (needs, blocks) for each recipe ('### ' under '## Recipes'), in the guide's
    order: ``needs`` the recipes its "Needs:" line links (the quick start, which every recipe
    names, left out); ``blocks`` its Python blocks."""
    out, inside = {}, False
    for slug, _, level, body in _sections(_guide()):
        if level == 2:
            inside = slug == "recipes"
            continue
        if not inside:
            continue
        first = body.strip().split("\n\n", 1)[0]
        assert first.startswith("**Needs:**"), f"recipe {slug} has no Needs line"
        links = re.findall(r"\]\(#([^)]+)\)", first)
        assert links and links[0] == QUICK_START, slug
        out[slug] = ([s for s in links[1:]], _section_blocks(body))
    return out


def _quick_start_blocks():
    body = next(b for s, _, _, b in _sections(_guide()) if s == QUICK_START)
    return _section_blocks(body)


def _digits(shown):
    """The rounding of a number as the guide shows it: half its last digit's unit."""
    return 0.5001 * 10.0 ** -len(shown.split(".")[1]) if "." in shown else 0.5001


def _shown(pattern, text):
    m = re.search(pattern, text)
    assert m, f"the guide has no {pattern!r}"
    return m.groups()


def _close_to(shown, value, where):
    assert abs(float(shown.replace("−", "-")) - value) <= _digits(shown), (where, shown, value)


# ----------------------------------------------------------------------------------------------
# stand-ins: IPython's shell, the window (gui/show.py), a fresh IPython
# ----------------------------------------------------------------------------------------------
class _Shell:
    """IPython's shell as analysis/dispoverlay.py looks at it: its event loop (None: none)."""

    def __init__(self, loop=None):
        self.active_eventloop, self.parent = loop, None

    def enable_gui(self, gui=None):
        self.active_eventloop = gui


def _fake_ipython(monkeypatch, loop=None):
    mod = types.ModuleType("IPython")
    shell = _Shell(loop)
    mod.get_ipython = lambda: shell
    monkeypatch.setitem(sys.modules, "IPython", mod)
    return shell


class _Window:
    """A stand-in for the mrLoadRet main window: the view it shows (None once it is closed)."""

    def __init__(self, backend, read_only):
        self.backend, self.v, self.read_only = backend, None, read_only

    def close(self):
        self.backend.close(self)


class _Backend:
    """gui/show.py as analysis/dispoverlay.py and cli.py use it. ``open_window`` as MATLAB's
    mrLoadRet and the port's MainWindow.open_view: the session open in the process (else the
    current folder's: mrGlobals), a view with this window as its figure made by mrOpenWindow
    (core/lastview.py mr_open_window: mrLastView.mat restored, else the first Anatomy/*.img), a
    read-only window making the session read-only. ``close`` as gui/mainwindow.py closeEvent:
    the last window is mrQuit (mrLastView.mat saved unless read-only, the session closed); one of
    several goes alone (its view deleted, nothing saved). ``quit`` is File > Quit (the others
    close first, nothing saved; then this one as the last). Qt's event loop does not run;
    ``enable_ipython_qt`` is %gui qt; ``wait_for_windows`` is the user closing the windows (File
    > Quit), counted."""

    def __init__(self):
        self.windows, self.waits, self.saved = [], 0, []

    def open_window(self, *, read_only=None, last_view="mrLastView.mat"):
        if not mlr.is_open:
            mr_globals()
            if not mlr.is_open:
                raise RuntimeError("(mrLoadRet) No mrSession.mat found in current directory")
        w = _Window(self, bool(mlr.read_only) if read_only is None else bool(read_only))
        if w.read_only:
            mlr.read_only = True
        w.v = mr_open_window(figure=w, last_view=last_view)
        self.windows.append(w)
        return w

    def open(self):
        """The windows still open (their views live)."""
        return [w for w in self.windows if w.v is not None and mlr.is_open
                and 1 <= w.v.view_num <= len(mlr.views) and mlr.views[w.v.view_num - 1] is w.v]

    def close(self, w):
        others = [x for x in self.open() if x is not w]
        v, w.v = w.v, None
        if v is None or not mlr.is_open:
            return
        if others:
            delete_view(v)
        else:
            if not w.read_only:
                self.saved.append(mr_save_view(v))
            close_session()

    def quit(self, w):
        for other in [x for x in self.open() if x is not w]:
            self.close(other)
        self.close(w)

    def session_windows(self):
        return self.open()

    def loop_running(self):
        return False

    def enable_ipython_qt(self):
        sys.modules["IPython"].get_ipython().enable_gui("qt")
        return True

    def install_message_handler(self):
        return lambda: None

    def wait_for_windows(self):
        self.waits += 1
        windows = self.open()
        if windows:
            self.quit(windows[-1])


def _backend(monkeypatch):
    backend = _Backend()
    monkeypatch.setattr(D, "_gui_backend", lambda quiet=False: backend)
    return backend


def _fake_show(monkeypatch, backend):
    """gui/show.py replaced by ``backend`` for the command's window path (cli.py imports it;
    mr_disp_overlay asks _gui_backend)."""
    import mrpytools.gui as G
    fake = types.ModuleType("mrpytools.gui.show")
    for name in ("open_window", "session_windows", "install_message_handler", "loop_running",
                 "enable_ipython_qt", "wait_for_windows"):
        setattr(fake, name, getattr(backend, name))
    monkeypatch.setattr(G, "show", fake, raising=False)
    monkeypatch.setitem(sys.modules, "mrpytools.gui.show", fake)
    monkeypatch.setattr(D, "_display_unavailable", lambda: None)
    monkeypatch.setattr(D, "_gui_backend", lambda quiet=False: backend)


def _fresh_ipython(backend, monkeypatch):
    """A new IPython: the last one's windows gone (closed with it), no session, no folder
    remembered read-only, no logging set up, an IPython without an event loop."""
    for w in backend.windows:
        w.v = None
    close_session()
    mlr_module._read_only_folders.clear()
    reset_logging()
    return _fake_ipython(monkeypatch, None)


def _run_recipe(slug, backend, monkeypatch, before=None):
    """The quick start, the recipes ``slug``'s Needs line names (in the guide's order), then the
    recipe's blocks -- each unchanged, in one namespace, in a fresh IPython. ``before``: block
    index -> what the user does before that block of the recipe. Returns the namespace."""
    recipes = _recipes()
    _fresh_ipython(backend, monkeypatch)
    ns = {"__name__": "ipython"}
    for block in _quick_start_blocks():
        _exec(block, ns)
    if slug is None:
        return ns
    needs, blocks = recipes[slug]
    for other in [s for s in recipes if s in needs]:
        for block in recipes[other][1]:
            _exec(block, ns)
    for k, block in enumerate(blocks):
        if before and k in before:
            before[k]()
        _exec(block, ns)
    return ns


def _session(scratch_home):
    """Tutorials 4-5's session (tests/test_tutorials.py _glm_session: Raw's four runs linked to
    their stimfiles, their concatenation, erAnal, the ROIs visual and late) and the session
    anatomy Anatomy/anat_t1.nii of tutorials 1 and 3 -- here the subject's head on the runs' grid,
    so that a pixel of an axial slice is a voxel of the scan. Returns (subject, home)."""
    subject, home = T._glm_session(scratch_home)
    os.makedirs(os.path.join(home, "Anatomy"))
    write(os.path.join(home, "Anatomy", "anat_t1.nii"), subject.base, subject.qE)
    return subject, home


def _regions():
    visual, late = er_box(ER_ACTIVE), er_box(LATE_ACTIVE)
    uniform = (er_box(ER_UNIFORM) | er_box(LATE_UNIFORM)) & ~(visual | late)
    return visual, late, uniform


def _overlay(v, name):
    """The view's current analysis' overlay ``name``."""
    for o in as_list(view_get(v, "analysis").overlays):
        if o.name == name:
            return o
    raise AssertionError(f"no overlay {name!r}: {view_get(v, 'overlayNames')}")


def _scan_map(o, scan=1):
    return np.asarray(as_cell_items(o.data)[scan - 1], dtype=float)


# ----------------------------------------------------------------------------------------------
# the truth: what white noise of SD ER_NOISE gives; the design written out from makeglm.m
# ----------------------------------------------------------------------------------------------
def _inverse_chi_moments(k, scale):
    """E and SD of sqrt(scale / X) for X ~ chi-square(k): a tSNR over its noise-free value when
    the variance is estimated from k degrees of freedom and divided by scale / k ... (the
    population SD of n frames: scale n, k = n - 1; the residuals of a line: scale k = n - 2)."""
    e = math.sqrt(scale / 2) * math.exp(math.lgamma((k - 1) / 2) - math.lgamma(k / 2))
    return e, math.sqrt(scale / (k - 2) - e * e)


def _check_tsnr(m, uniform, k, scale, where):
    """``m``'s voxels of intensity 120 against tSNR = 120 / 0.8 = 150 times sqrt(scale / X),
    X ~ chi-square(k): their mean within 5 standard errors, every voxel within the two-sided
    1e-6 quantiles over the voxels (Wilson-Hilferty)."""
    vals = m[uniform]
    e, sd = _inverse_chi_moments(k, scale)
    true = 120.0 / ER_NOISE
    assert abs(vals.mean() / true - e) < 5 * sd / math.sqrt(vals.size), (where, vals.mean())
    z = T._two_sided_z(1e-6 / vals.size)
    lo, hi = (k * (1 - 2 / (9 * k) + s * z * math.sqrt(2 / (9 * k))) ** 3 for s in (-1, 1))
    ratio = vals / true
    assert ratio.min() > math.sqrt(scale / hi) and ratio.max() < math.sqrt(scale / lo), where
    return vals.mean()


def _ar1(n, rho):
    """The correlation matrix of AR(1) noise of coefficient ``rho`` (variance 1) over n frames."""
    return rho ** np.abs(np.subtract.outer(np.arange(n), np.arange(n)))


def _r_spread(model, filters, rho=0.0):
    """The SD of the guide's r for voxels without a response, from the processing: Var(r) ~
    m'Cm / (|m|^2 tr C) -- the ratio of E[(m'y)^2] to E[|y|^2] |m|^2, to first order in one
    over the frames --, C the covariance of the processed noise: each run's noise (white, or
    AR(1) of coefficient ``rho``) put through its detrend, filter and mean removal
    (tests/test_tutorials.py _run_operator), the runs independent (the guide's removal of the
    whole series' mean then changes nothing: each run's mean is 0)."""
    num = den = 0.0
    start = 0
    for f in filters:
        P = T._run_operator(f)
        C = P @ _ar1(f.size, rho) @ P.T
        m = model[start:start + f.size]
        num += float(m @ C @ m)
        den += float(np.trace(C))
        start += f.size
    return math.sqrt(num / (den * float(model @ model)))


def _null_r(model, filters, rng, n_voxels=20000, rho=0.0):
    """The guide's r for simulated voxels without a response: noise white (or AR(1) with
    coefficient rho, of variance 1) in each run's analysed frames, put through concatTSeries'
    processing of the run (tests/test_tutorials.py _run_operator), the series' mean removed as the
    guide does."""
    parts = []
    for f in filters:
        n = f.size
        e = rng.normal(size=(n + 50, n_voxels))
        x = np.empty_like(e)
        x[0] = e[0]
        for t in range(1, e.shape[0]):
            x[t] = rho * x[t - 1] + math.sqrt(1 - rho * rho) * e[t]
        parts.append(T._run_operator(f) @ x[50:])
    y = np.concatenate(parts)
    y = y - y.mean(axis=0)
    return (model @ y) / np.sqrt((y ** 2).sum(axis=0) * (model @ model))


def _design(stimvol, hrf, filters, processed=True, detrend=True):
    """makeglm's design written out from makeglm.m and the guide's words: each condition's events
    convolved with the HRF (its first value taken off, as makeglm does) run by run, then -- when
    ``processed`` -- the mean removed, the run's slope taken out (mrPyTools' default;
    ``detrend=False`` is MATLAB's makeglm), the run's high-pass filter (``filters``: ones for
    'Detrend only'), the mean removed; unprocessed: each run's mean removed only."""
    h = np.ravel(hrf) - np.ravel(hrf)[0]
    starts = np.concatenate([[0], np.cumsum([f.size for f in filters])])
    X = np.zeros((starts[-1], len(stimvol)))
    for r, f in enumerate(filters):
        n = f.size
        for c, vols in enumerate(stimvol):
            frames = np.asarray(vols, int) - 1 - starts[r]
            ev = np.zeros(n)
            ev[frames[(frames >= 0) & (frames < n)]] = 1.0
            col = np.convolve(ev, h)[:n]
            col = col - col.mean()
            if processed:
                if detrend:
                    col = T._detrend(col)
                col = np.real(np.fft.ifft(np.fft.fft(col) * f))
                col = col - col.mean()
            X[starts[r]:starts[r + 1], c] = col
    return X


def _noise_free(subject, hrf, filters, late):
    """The guide's least-squares estimates of a responding voxel of ``late`` (else visual)
    without noise, every run processed with ``filters`` (data and design alike)."""
    y, _ = T._glm_truth(subject, filters, late)
    return np.linalg.pinv(_design(subject.stimvol(), hrf, filters)) @ y


# ----------------------------------------------------------------------------------------------
# the quick start and the recipes, each after its Needs, on synthetic data
# ----------------------------------------------------------------------------------------------
def test_the_quick_start_and_the_recipes_on_synthetic_data(scratch_home, headless_ui,
                                                            monkeypatch, capsys, request):
    subject, home = _session(scratch_home)
    monkeypatch.chdir(scratch_home)                # (IPython started in the home folder)
    backend = _backend(monkeypatch)
    flat = T._flat_prose(_guide())
    visual, late, uniform = _regions()
    active = visual | late
    null = ~active
    n = 120

    # ---- the quick start: a read-only window with tSNR; IPython's event loop turned on
    ns = _run_recipe(None, backend, monkeypatch)
    assert len(backend.windows) == 1 and backend.waits == 0
    w = ns["w"]
    assert w is backend.windows[0].v is D.get_mlr_view() and backend.windows[0].read_only
    assert mlr.read_only
    assert view_get(w, "curGroup") == 1 and view_get(w, "curScan") == 1
    assert view_get(w, "overlayNames") == ["tSNR", "mean_intensity"]
    assert ns["analysis"].name == "mrDispOverlayAnal" and "lists tSNR and mean_intensity" in flat
    turned_on = ("(mrDispOverlay) Qt's event loop turned on in IPython (as %gui qt does): the "
                 "window stays live while the prompt waits")
    assert turned_on in headless_ui.messages and f'"{turned_on}"' in flat
    assert sys.modules["IPython"].get_ipython().active_eventloop == "qt"
    plain = _check_tsnr(ns["tsnr"], uniform, n - 1, n, "the quick start's tSNR")
    assert round(plain, -1) == 150 and "the map is about 150 in the region of intensity 120" in flat
    assert ns["tsnr"][active].mean() < plain - 20      # ("lower where voxels respond")
    np.testing.assert_array_equal(_scan_map(_overlay(w, "tSNR")), ns["tsnr"])
    assert ns["d"].groupNum == 1.0                     # (load_scan by name: the number)
    assert list(ns["tsnr"].shape) == [int(x) for x in np.ravel(view_get(ns["v"], "scanDims", 1,
                                                                        "Raw"))]
    from mrpytools.plot.interrogators import run_interrogator
    spec = run_interrogator(w, "timecoursePlot", [12, 12, 5])    # (a click: series, spectrum)
    assert spec.name == "timecoursePlot" and len(spec.panels) == 2
    assert spec.panels[0].xlabel == "Volumes" and spec.panels[1].xlabel == "FFT components"
    assert len(spec.panels[0].traces[0].y) == n
    probe = new_view()           # (a map of another shape, here transposed, is not installed)
    with pytest.warns(UserWarning, match=r"\(viewSet:newOverlay\) Incorrect data array size"):
        D.mr_disp_overlay(np.transpose(ns["tsnr"]), 1, 1, probe, overlayName="transposed")
    assert "transposed" not in (view_get(probe, "overlayNames") or [])
    # no anatomy to restore (no mrLastView.mat; anat_t1.nii is no .img): only black
    assert view_get(w, "numBase") == 0
    assert not os.path.exists(os.path.join(home, "mrLastView.mat"))

    # ---- tSNR of every run, detrended: one overlay with a map per scan; the slider from IPython
    headless_ui.calls.clear()
    ns = _run_recipe(TSNR, backend, monkeypatch)
    w = D.get_mlr_view()
    assert w is ns["w"] and len(backend.open()) == 1
    o = _overlay(w, "tSNR_detrended")
    assert ns["scans"] == [1, 2, 3, 4] and np.ravel(o.params.scanNum).tolist() == [1, 2, 3, 4]
    for s in ns["scans"]:
        data = np.asarray(nifti.read_nifti(os.path.join(home, "Raw", "TSeries",
                                                        f"run0{s}.nii"))[0], float)[..., 8:]
        t = np.arange(n, dtype=float)
        fit = np.polynomial.polynomial.polyfit(t, data.reshape(-1, n).T, 1)
        rest = data.reshape(-1, n) - (fit[0][:, None] + fit[1][:, None] * t)
        expected = data.mean(axis=3) / np.sqrt((rest ** 2).sum(axis=1) / (n - 2)).reshape(
            data.shape[:3])
        np.testing.assert_allclose(_scan_map(o, s), expected, rtol=1e-9)
        assert round(_check_tsnr(_scan_map(o, s), uniform, n - 2, n - 2, f"run {s}"), -1) == 150
    assert np.isnan(ns["tsnr_map"](np.full((2, 2, 2, 10), 5.0))).all()     # (a constant series)
    assert "both versions are about 150 in the region of intensity 120" in flat
    assert view_get(w, "curScan") == 2
    assert headless_ui.calls_to("refresh_display")[-1].args[0] == view_get(w, "viewNum")

    # ---- correlation with the stimulus model
    ns = _run_recipe(CORR, backend, monkeypatch)
    d, r, model, w = ns["d"], ns["r"], ns["model"], ns["w"]
    assert view_get(ns["v"], "groupNum", "Concatenation") == 2 and d.groupNum == 2.0
    assert d.data.shape == (24, 24, 10, 480)
    for got, true in zip(as_cell_items(d.stimvol), subject.stimvol()):
        np.testing.assert_array_equal(np.ravel(got), true)
    assert [str(x) for x in np.ravel(d.stimNames)] == ["contrast=25", "contrast=50",
                                                         "contrast=100"]
    from mrpytools.analysis.glm import make_glm
    from mrpytools.analysis.glmv2.hrf import hrf_double_gamma
    hrf = np.ravel(ns["hrf"])
    params, again = hrf_double_gamma(None, 1.5, None, True)
    assert (params.x, params.y, params.z) == (6.0, 16.0, 6.0) and d.tr == 1.5
    np.testing.assert_array_equal(np.ravel(again), hrf)
    assert hrf.size == 32 and 4.5 <= 1.5 * np.argmax(hrf) + 0.75 <= 6.0     # (48 s; the peak)
    assert not [c for c in headless_ui.calls_to("params_dialog")
                if c.args[0] == "Set model HRF parameters"]
    filters = [np.ravel(f) for f in as_cell_items(d.concatInfo.hipassfilter)]
    np.testing.assert_allclose(filters[0], T._hipass(n, 1.5, 0.01), atol=1e-12)
    X = _design(subject.stimvol(), hrf / hrf.max(), filters)
    np.testing.assert_allclose(d.scm, X, atol=1e-9)
    np.testing.assert_allclose(model, X.sum(axis=1), atol=1e-9)
    # fix_detrend=False: MATLAB's makeglm, the slope left in
    matlab = make_glm(d.copy(deep=False), hrf / hrf.max(), fix_detrend=False)
    np.testing.assert_allclose(matlab.scm, _design(subject.stimvol(), hrf / hrf.max(), filters,
                                                   detrend=False), atol=1e-9)
    assert np.abs(matlab.scm - X).max() > 1e-3
    # with an unprocessed model r comes out lower in both responding regions
    X_raw = _design(subject.stimvol(), hrf / hrf.max(), filters, processed=False)
    m_raw = X_raw.sum(axis=1)
    y = ns["y"]
    r_raw = (y @ m_raw) / np.sqrt((y ** 2).sum(axis=3) * (m_raw @ m_raw))
    for region in (visual, late):
        assert r_raw[region].mean() < r[region].mean() - 0.05
    o = _overlay(w, "r")
    assert view_get(w, "curGroup") == 2 and o.colormapType == "setRangeToMaxAroundZero"
    np.testing.assert_array_equal(o.clip, [[0.2, -0.2]])
    from mrpytools.core.colormaps import eval_colormap
    hot_cold = eval_colormap("hotColdCmap", 256)
    np.testing.assert_array_equal(o.colormap, hot_cold)
    np.testing.assert_allclose(hot_cold[0], [1, 1, 1])     # (white at both ends, black at 0)
    np.testing.assert_allclose(hot_cold[-1], [1, 1, 1])
    assert np.allclose(hot_cold[128], 0) and hot_cold[100, 2] > hot_cold[100, 0]   # (blue below)
    assert hot_cold[200, 0] > hot_cold[200, 2]                                     # (red above)
    # the strongest voxels are the responding ones, the clip between the two kinds
    assert set(np.argsort(-np.abs(r).ravel())[:active.sum()]) == set(np.flatnonzero(active))
    largest_null, smallest = np.abs(r[null]).max(), r[active].min()
    assert largest_null < 0.2 < smallest
    for pattern, value in ((r"the largest \|r\| among them is ([0-9.]+)", largest_null),
                           (r"the smallest r is ([0-9.]+)", smallest),
                           (r"with a standard deviation of ([0-9.]+), about 1/√480",
                            r[null].std())):
        _close_to(_shown(pattern, flat)[0], value, pattern)
    assert f"The r of the {null.sum()} voxels without a response" in flat
    # ... their spread against the one computed from the processing (5 standard errors of the
    # SD of 5520 values, and 1 % for the first-order formula)
    sd_white = _r_spread(model, filters)
    assert abs(r[null].std() / sd_white - 1) < 5 / math.sqrt(2 * null.sum()) + 0.01
    assert abs(sd_white * math.sqrt(480) - 1) < 0.01                    # ("about 1/√480")
    assert abs(r[null].mean()) < 5 * sd_white / math.sqrt(null.sum())
    # ... and noise correlated from one frame to the next widens it: by about a fifth for a
    # correlation of 0.3 -- the ratio from the processing, against a simulation (5 standard
    # errors of the ratio of two SDs of 20000 values each)
    ratio = _r_spread(model, filters, rho=0.3) / sd_white
    assert round(ratio - 1, 1) == 0.2, ratio
    rng = np.random.default_rng(11)
    simulated = (_null_r(model, filters, rng, rho=0.3).std()
                 / _null_r(model, filters, rng).std())
    assert abs(simulated / ratio - 1) < 5 / math.sqrt(20000) + 0.005, (simulated, ratio)
    assert "for a correlation of 0.3 between neighbouring frames, by about a fifth" in flat
    assert "judged against the white-noise spread 1/√480 a voxel's r overstates" in flat
    # the memory paragraph: the size, single precision, a slice alone
    _close_to("3", 104 * 104 * 72 * 480 * 8 / 1e9, "3 GB per copy")
    assert "104 × 104 × 72 voxels and 480 frames is 3 GB in double precision" in flat
    snippets = re.findall(r"`(load_scan\(v, 1, \"Concatenation\", [^`]+\))`", flat)
    assert len(snippets) == 2, snippets
    for snippet in snippets:
        part = eval(snippet, ns)
        if "single" in snippet:
            assert part.data.dtype == np.float32
            np.testing.assert_allclose(part.data, d.data, rtol=1e-6)
        else:
            np.testing.assert_array_equal(part.data, d.data[:, :, 4:5])
    assert "reads slice 5 alone" in flat

    # ---- a difference between two conditions
    ns = _run_recipe(COND, backend, monkeypatch)
    peak, maps, inside, w = ns["peak"], ns["maps"], ns["inside"], ns["w"]
    assert peak.shape == (3, 24, 24, 10) and active[~inside].sum() == 0
    names = view_get(w, "overlayNames")
    assert names[-3:] == ["contrast100", "contrast25", "difference"] and "r" in names
    for name, m in zip(names[-3:], maps):
        o = _overlay(w, name)
        np.testing.assert_array_equal(_scan_map(o), m)
        assert o.colormapType == "setRangeToMaxAroundZero" and np.isnan(m[~inside]).all()
    d = ns["d"]
    for k in range(4):                      # (percentSignal: each run's mean is 1, pct's 0)
        assert abs(ns["pct"][..., k * n:(k + 1) * n].mean(axis=3)).max() < 1e-4
        assert abs(d.scm[k * n:(k + 1) * n].mean(axis=0)).max() < 1e-12
    diff = peak[2] - peak[0]
    S = T._noise_covariance(filters)
    c = np.array([-1.0, 0.0, 1.0])
    for region, is_late in ((visual, False), (late, True)):
        y_true, scales = T._glm_truth(subject, filters, is_late)
        e = T._glm_expect(d.scm, y_true, scales, S)
        z = T._two_sided_z(1e-6 / (4 * region.sum()))
        for k in range(3):
            assert np.abs(peak[k][region] - e["b"][k]).max() < z * math.sqrt(e["cov"][k, k])
        assert np.abs(diff[region] - c @ e["b"]).max() < z * math.sqrt(c @ e["cov"] @ c)
        np.testing.assert_allclose(e["b"], _noise_free(subject, hrf / hrf.max(), filters,
                                                       is_late), atol=1e-9)
        if not is_late:
            assert (diff[region] > 0).all()            # (the sign the truth gives, every voxel)
            e_raw = T._glm_expect(X_raw, y_true, scales, S)   # (an unprocessed model: biased)
            assert np.max(np.abs(e_raw["b"] / [1.0, 1.5, 2.0] - 1)) > 0.2, e_raw["b"]
    true = np.array([1.0, 1.5, 2.0])
    ones = [np.ones(f.size) for f in filters]
    h = hrf / hrf.max()
    b_visual, b_late = (_noise_free(subject, h, filters, k) for k in (False, True))
    b1_visual, b1_late = (_noise_free(subject, h, ones, k) for k in (False, True))
    # visual: the averages over its voxels; noise-free 3 to 4 % low; 'Detrend only' 2 to 7 % high
    for s, k in zip(_shown(r"in the example, ([0-9.]+), ([0-9.]+) and ([0-9.]+) % on average "
                           r"over the voxels of `visual`", flat), range(3)):
        _close_to(s, peak[k][visual].mean(), "visual's averages")
    lo, hi, *values = _shown(r"Even without noise these would be (\d+) to (\d+) % low \(([0-9.]+), "
                             r"([0-9.]+) and ([0-9.]+)\)", flat)
    for s, b in zip(values, b_visual):
        _close_to(s, b, "visual noise-free")
    low = np.round(100 * (1 - b_visual / true))
    assert (low.min(), low.max()) == (int(lo), int(hi)), b_visual
    lo, hi = _shown(r"the same fit is (\d+) to (\d+) % high", flat)
    high = np.round(100 * (b1_visual / true - 1))
    assert (high.min(), high.max()) == (int(lo), int(hi)), b1_visual
    # late: its averages, noise-free and declining with contrast, 'Detrend only' 15 to 18 % low
    lo, hi = _shown(r"come out between ([0-9.]+) and ([0-9.]+) %", flat)
    late_means = [peak[k][late].mean() for k in range(3)]
    _close_to(lo, min(late_means), "late's smallest")
    _close_to(hi, max(late_means), "late's largest")
    for s, b in zip(_shown(r"-- ([0-9.]+), ([0-9.]+) and ([0-9.]+) % even without noise", flat),
                    b_late):
        _close_to(s, b, "late noise-free")
    assert b_late[0] > b_late[1] > b_late[2]           # ("smaller the higher the contrast")
    lo, hi, plo, phi = _shown(r"with 'Detrend only' they would be ([0-9.]+) to ([0-9.]+) %, "
                              r"(\d+) to (\d+) % low", flat)
    _close_to(lo, b1_late.min(), "late detrend only")
    _close_to(hi, b1_late.max(), "late detrend only")
    short = np.round(100 * (1 - b1_late / 1.5))
    assert (short.min(), short.max()) == (int(plo), int(phi)), b1_late
    assert 1 - b_late.max() / 1.5 > 2 * (1 - b1_late.min() / 1.5)   # (most of it: the filter)
    # the difference: about 1 % in visual, about 0 in late (-0.07 % without noise)
    assert abs(diff[visual].mean() - 1) < 0.1 and abs(diff[late].mean()) < 0.1
    _close_to(_shown(r"about 0 in those of `late` \(([−0-9.]+) % without noise\)", flat)[0],
              b_late[2] - b_late[0], "late's difference noise-free")
    assert "about 1 % in the voxels of `visual`" in flat
    assert "A wrong HRF can make equal responses look different" in flat
    # the voxels without a response, inside the mask: within the noise of their own intensity
    e0 = T._glm_expect(d.scm, np.zeros(480), [1.0] * 4, S)
    rest = inside & ~active
    z = T._two_sided_z(1e-6 / rest.sum())
    sd120 = math.sqrt(c @ e0["cov"] @ c)
    assert (np.abs(diff[rest]) < z * sd120 * 120.0 / subject.base[rest]).all()
    # the mask shown as an overlay first, as the guide suggests
    (show_mask,) = re.findall(r"`(mr_disp_overlay\(inside \* 1\.0, [^`]+\))`", flat)
    eval(show_mask, ns)
    np.testing.assert_array_equal(_scan_map(_overlay(w, "mask")), inside * 1.0)
    # (an option with a list gives each overlay its own)
    _, a = D.mr_disp_overlay(maps, 1, "Concatenation", new_view(), overlayNames=["a", "b", "c"],
                             clip=[[0.2, -0.2], [0.2, -0.2], [0.3, -0.3]])
    assert [o.clip.tolist() for o in as_list(a.overlays)] == [[[0.2, -0.2]], [[0.2, -0.2]],
                                                             [[0.3, -0.3]]]

    # ---- into erAnal: the overlay joins it; a click runs eventRelatedPlot
    er_file = os.path.join(home, "Concatenation", "erAnal", "erAnal.mat")
    before = os.stat(er_file).st_mtime_ns
    ns = _run_recipe(ERANAL, backend, monkeypatch)
    w, r = ns["w"], ns["r"]
    assert view_get(w, "analysisNames")[int(view_get(w, "curAnalysis")) - 1] == "erAnal"
    assert view_get(w, "overlayNames") == ["r2", "correlation"]
    assert view_get(w, "curOverlay") == 2
    assert view_get(w, "overlay").interrogator == "eventRelatedPlot"
    spec = run_interrogator(w, "eventRelatedPlot", [12, 12, 5])
    titles = {(p.row, p.col): p.title for p in spec.panels}
    r2 = float(_scan_map(_overlay(w, "r2"))[11, 11, 4])         # (the window's (12,12,5))
    assert titles[(1, 0)] == f"Voxel (12,12,5): r2={r2:0.3f}" and f'"{titles[(1, 0)]}"' in flat
    assert "the window's voxel (12,12,5) is `tsnr[11, 11, 4]`" in flat
    assert os.stat(er_file).st_mtime_ns == before
    # (without interrogator=: timecoursePlot; fix_interrogator: the analysis' own; a same-named
    #  overlay replaced)
    probe = new_view()
    D.mr_disp_overlay(r, 1, ns["er"], probe, overlayName="plain")
    assert view_get(probe, "overlay").interrogator == "timecoursePlot"
    D.mr_disp_overlay(r, 1, ns["er"], probe, overlayName="r2", fix_interrogator=True)
    assert view_get(probe, "overlayNames") == ["r2"]
    assert view_get(probe, "overlay").interrogator == "eventRelatedPlot"
    np.testing.assert_array_equal(_scan_map(_overlay(probe, "r2")), r)

    # ---- saving: the user closes the window first; the Saving line printed; read-only again
    target = os.path.join(home, "Concatenation", "mrDispOverlayAnal", "rMap.mat")
    capsys.readouterr()
    ns = _run_recipe(SAVE, backend, monkeypatch,
                     before={0: lambda: backend.close(backend.open()[-1])})
    printed = capsys.readouterr()
    assert f"Saving {target}...done" in printed.err.splitlines()
    assert printed.out.strip().splitlines()[-1] == "['r']"          # (the loading block)
    assert not backend.open() and not backend.saved            # (read-only: nothing saved)
    assert not os.path.exists(os.path.join(home, "mrLastView.mat"))
    saved = matfile.loadmat(target)["rMap"]
    assert saved.name == "rMap" and saved.type == "mrDispOverlayAnal"
    assert [o.name for o in as_list(saved.overlays)] == ["r"]
    assert mlr.read_only and view_get(ns["v"], "analysisNames") == ["rMap"]
    assert "`…/Concatenation/mrDispOverlayAnal/rMap.mat`" in flat
    # (refused while read-only, before anything is written)
    with pytest.raises(ReadOnlySessionError):
        D.mr_disp_overlay(ns["r"], 1, "Concatenation", None, saveName="other")
    assert not os.path.exists(os.path.join(os.path.dirname(target), "other.mat"))
    # running the save block again merges into the file: the question, Merge without a window
    headless_ui.calls.clear()
    _exec(_recipes()[SAVE][1][0], ns)
    asked = [c for c in headless_ui.calls_to("params_dialog")
             if c.args[0] == "rMap.mat already exists"]
    assert asked and "(saveAnalysis) Merging with old analysis" in headless_ui.messages
    assert [o.name for o in as_list(matfile.loadmat(target)["rMap"].overlays)] == ["r"]
    from mrpytools.edit.filesave import SAVE_METHODS
    assert SAVE_METHODS[0] == "Merge" and "Merge, Rename or Overwrite" in flat
    # into a view whose group has a current analysis (erAnal): renamed, saved whole
    from mrpytools.io.session import load_analysis_file
    open_session(SESSION, read_only=False)
    v = new_view()
    view_set(v, "curGroup", "Concatenation")
    view_set(v, "newAnalysis", load_analysis_file(er_file))
    D.mr_disp_overlay(ns["r"], 1, "Concatenation", v, saveName="rMap", overlayName="r")
    joined = matfile.loadmat(os.path.join(home, "Concatenation", "erAnal", "rMap.mat"))["rMap"]
    assert joined.type == "erAnal" and [o.name for o in as_list(joined.overlays)] == ["r2", "r"]
    assert view_get(v, "analysisNames") == ["rMap"] and os.stat(er_file).st_mtime_ns == before
    assert "(`Concatenation/erAnal/rMap.mat`)" in flat
    close_session()

    # ---- NIfTI files for the terminal command, then its lines
    ns = _run_recipe(EXPORT, backend, monkeypatch)
    folder = os.path.join(scratch_home, "mr_disp_overlay_maps")
    assert ns["folder"] == folder
    data, hdr = nifti.read_nifti(os.path.join(folder, "r.nii"))
    np.testing.assert_allclose(data, ns["r"].astype(np.float32))
    data4, _ = nifti.read_nifti(os.path.join(folder, "peaks.nii"))
    assert data4.shape == (24, 24, 10, 3)
    np.testing.assert_allclose(data4[..., 2], ns["peak"][2].astype(np.float32))
    with pytest.raises(FileExistsError):               # (a second run: nothing overwritten)
        _exec(_recipes()[EXPORT][1][0], ns)
    _check_command_lines(scratch_home, home, ns["r"], ns["peak"], monkeypatch, capsys)
    monkeypatch.setattr(D, "_gui_backend", lambda quiet=False: backend)   # (IPython's again)

    # ---- a picture for a figure (vispy: the real one, or a stand-in where it is missing)
    pngs = _vispy_io(monkeypatch, request)
    ns = _run_recipe(PICTURE, backend, monkeypatch)
    img, r = ns["img"], ns["r"]
    assert img.shape == (24, 24, 3) and img.min() >= 0 and img.max() <= 1
    from mrpytools.render.display import refresh_display
    # setRangeToMaxAroundZero: from minus to plus the largest absolute value shown in the slice
    out = refresh_display(ns["fig_view"])
    shown = np.abs(r[:, :, 4])[np.abs(r[:, :, 4]) >= 0.2]
    np.testing.assert_allclose(np.ravel(out.overlays.colorRange)[:2],
                               [-shown.max(), shown.max()], rtol=1e-6)
    assert "from minus to plus the largest absolute value shown in the slice" in flat
    base_only = new_view()
    from mrpytools.io.anat import load_anat
    load_anat(base_only, "anat_t1.nii")
    view_set(base_only, "sliceOrientation", "axial")
    view_set(base_only, "curSlice", 5)
    plain_img = refresh_display(base_only).img
    coloured = np.any(np.abs(img - plain_img) > 1e-9, axis=2)
    assert coloured.sum() == (np.abs(r[:, :, 4]) >= 0.2).sum() == 60      # (36 visual, 24 late)
    png = os.path.join(scratch_home, "mr_disp_overlay_figures", "r_slice5.png")
    pixels = np.round(255 * img).astype(np.uint8)
    if pngs is None:                                    # (a real PNG: its header, its pixels)
        with open(png, "rb") as f:
            head = f.read(24)
        assert head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR"
        assert struct.unpack(">II", head[16:24]) == (img.shape[1], img.shape[0])
        # (read without vispy.io.read_png, which needs Pillow -- not in his venv: his run of
        #  2026-12-08 14:53 failed there with 'read_png requires the Pillow package')
        np.testing.assert_array_equal(_read_simple_png(png)[..., :3], pixels)
    else:
        assert [p for p, _ in pngs] == [png]
        np.testing.assert_array_equal(pngs[0][1], pixels)
    # NaN is not drawn: a map with NaN at a responding voxel leaves that pixel the anatomy's
    with_nan = r.copy()
    with_nan[11, 11, 4] = np.nan
    D.mr_disp_overlay(with_nan, 1, "Concatenation", ns["fig_view"], overlayName="withNaN",
                      colormapType="setRangeToMaxAroundZero", cmap="hotColdCmap",
                      clip=[0.2, -0.2])
    changed = np.any(np.abs(refresh_display(ns["fig_view"]).img - plain_img) > 1e-9, axis=2)
    assert changed.sum() == 59

    # ---- MATLAB's option strings (after the quick start)
    _fresh_ipython(backend, monkeypatch)
    ns = {"__name__": "ipython"}
    for block in _quick_start_blocks():
        _exec(block, ns)
    capsys.readouterr()
    _exec(_block(STRINGS), ns)
    assert capsys.readouterr().out.strip() == "tSNR_strings [[100. 200.]]"
    assert ns["a"].overlays[0].name == "tSNR_strings"
    assert not headless_ui.errors


def _read_simple_png(path):
    """The pixels of a PNG as vispy.io.write_png writes it -- 8-bit RGB or RGBA, one IDAT
    stream, no interlace, filter type 0 on every row -- read with zlib alone: vispy.io.read_png
    needs Pillow, which his venv does not have. Every chunk's CRC is checked."""
    import zlib
    with open(path, "rb") as f:
        data = f.read()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat, ihdr = 8, b"", None
    while pos < len(data):
        n = struct.unpack(">I", data[pos:pos + 4])[0]
        kind, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + n]
        assert zlib.crc32(kind + body) & 0xFFFFFFFF == \
            struct.unpack(">I", data[pos + 8 + n:pos + 12 + n])[0], kind
        if kind == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", body)
        elif kind == b"IDAT":
            idat += body
        elif kind == b"IEND":
            break
        pos += 12 + n
    width, height, depth, colour, compression, filtering, interlace = ihdr
    assert depth == 8 and colour in (2, 6) and (compression, filtering, interlace) == (0, 0, 0)
    channels = 3 if colour == 2 else 4
    rows = np.frombuffer(zlib.decompress(idat), dtype=np.uint8).reshape(height,
                                                                        1 + width * channels)
    assert np.all(rows[:, 0] == 0)                      # (filter type 0, as vispy writes)
    return rows[:, 1:].reshape(height, width, channels)


def _vispy_io(monkeypatch, request):
    """vispy.io for the figure recipe -- the venv's (his Mac); else, where this Python has no
    vispy (the sandbox), the repository's .venv's, pure Python as tools/sandbox_gl takes it,
    imported now and its modules dropped after the test; else a stand-in whose write_png records
    what it was given. Returns None for a real vispy, else the stand-in's (path, data) list."""
    try:
        import vispy.io  # noqa: F401
        return None
    except ImportError:
        pass
    sites = sorted(glob.glob(os.path.join(T.REPO, ".venv", "lib", "python3*", "site-packages")))
    if sites:
        before = set(sys.modules)
        sys.path.append(sites[-1])
        try:
            import vispy.io  # noqa: F401
            ok = True
        except Exception:  # noqa: BLE001  (a .venv of another platform: the stand-in)
            ok = False
        finally:
            sys.path.remove(sites[-1])
        added = [m for m in set(sys.modules) - before
                 if (getattr(sys.modules[m], "__file__", None) or "").startswith(sites[-1])]

        def drop():
            for m in added:
                sys.modules.pop(m, None)
        request.addfinalizer(drop)
        if ok:
            return None
        drop()
    calls = []
    vispy = types.ModuleType("vispy")
    vio = types.ModuleType("vispy.io")
    vio.write_png = lambda path, data: calls.append((path, np.array(data)))
    vispy.io = vio
    monkeypatch.setitem(sys.modules, "vispy", vispy)
    monkeypatch.setitem(sys.modules, "vispy.io", vio)
    return calls


def _command_lines():
    lines = [line for line, _ in T._shell_lines(_guide()) if line.startswith("mrpytools ")]
    assert len(lines) == 3 and all(l.startswith("mrpytools disp-overlay ") for l in lines)
    return lines


def _check_command_lines(scratch_home, home, r, peak, monkeypatch, capsys):
    """The guide's three `mrpytools disp-overlay` lines, through cli.main (which works in the
    session's folder: back to the home folder after each): the read-only window with r.nii
    (overlay r, the colormap and clip given; closing it writes nothing), the 4-D file (three
    overlays named; by default '<file> (frame k)'), and --save-name (the analysis saved,
    '(mrDispOverlay) Saved ...'; an existing file refused)."""
    window_line, frames_line, save_line = _command_lines()
    backend = _Backend()
    seen = []
    real_wait = backend.wait_for_windows

    def wait():                     # (the window's overlays, before the user closes it)
        v = backend.open()[-1].v
        seen.append((view_get(v, "overlayNames"), view_get(v, "overlay"), view_get(v, "curScan"),
                     [_scan_map(_overlay(v, x)) for x in view_get(v, "overlayNames")]))
        real_wait()
    backend.wait_for_windows = wait
    _fake_show(monkeypatch, backend)
    flat = T._flat_prose(_guide())
    last_view = os.path.join(home, "mrLastView.mat")

    def run(argv):
        status = cli.main(argv)
        assert os.getcwd() == home                    # (cmd_disp_overlay works in the session)
        os.chdir(scratch_home)
        return status

    assert run(shlex.split(window_line)[1:]) == 0
    w = backend.windows[-1]
    assert w.read_only and backend.waits == 1 and not mlr.is_open   # (waited; closed: mrQuit)
    assert not os.path.exists(last_view) and not backend.saved
    assert "as overlay `r` of scan 1 (by default an overlay is named after its file)" in flat
    names, o, scan, maps = seen[-1]
    assert names == ["r"] and scan == 1
    np.testing.assert_allclose(maps[0], r.astype(np.float32))
    assert o.colormapType == "setRangeToMaxAroundZero"
    np.testing.assert_array_equal(o.clip, [[0.2, -0.2]])
    assert run(shlex.split(frames_line)[1:]) == 0
    names, _, _, maps = seen[-1]
    assert names == ["contrast25", "contrast50", "contrast100"]
    for k in range(3):
        np.testing.assert_allclose(maps[k], peak[k].astype(np.float32))
    # without --overlay-names: the file's name and the frame
    peaks = os.path.join(scratch_home, "mr_disp_overlay_maps", "peaks.nii")
    assert run(["disp-overlay", "--read-only", home, peaks, "--group", "Concatenation"]) == 0
    assert seen[-1][0] == ["peaks (frame 1)", "peaks (frame 2)", "peaks (frame 3)"]
    assert "`peaks (frame 1)`, `peaks (frame 2)` and `peaks (frame 3)`" in flat
    assert not os.path.exists(last_view)
    capsys.readouterr()
    assert run(shlex.split(save_line)[1:]) == 0
    target = os.path.join(home, "Concatenation", "mrDispOverlayAnal", "rFromFile.mat")
    out = capsys.readouterr().out.strip().splitlines()[-1]
    assert out == f"(mrDispOverlay) Saved {target} (1 overlay(s))" and not mlr.is_open
    assert [o.name for o in as_list(matfile.loadmat(target)["rFromFile"].overlays)] == ["r"]
    assert "`Concatenation/mrDispOverlayAnal/rFromFile.mat`" in flat
    assert run(shlex.split(save_line)[1:]) == 1         # (an existing file: refused)
    assert "give --overwrite" in capsys.readouterr().err
    # a map of other dimensions is resampled through the two sforms (nearest by default): the
    # map on a grid of 1.5 mm in the scan's frame comes back as the scan's map
    from mrpytools.io.matfile import MatStruct
    open_session(home, read_only=True)
    v = new_view()
    q = np.asarray(view_get(v, "scanSform", 1, "Concatenation"), float)
    fine = np.repeat(np.repeat(np.repeat(r, 2, 0), 2, 1), 2, 2)
    qf = q.copy()
    qf[:3, :3] = q[:3, :3] / 2
    qf[:3, 3] = q[:3, 3] - 0.75 * np.sign(np.diag(q[:3, :3]))
    pd = np.ones((8, 1))
    pd[1:4, 0] = 1.5
    finer = os.path.join(scratch_home, "mr_disp_overlay_maps", "r_fine.nii")
    nifti.write_nifti(finer, fine.astype(np.float32),
                      MatStruct(pixdim=pd, qform44=qf, qform_code=1.0, sform44=qf, sform_code=1.0),
                      "float32")
    (got,), names = D.load_overlay_maps(v, [finer], 1, "Concatenation")
    assert names == ["r_fine"] and got.shape == r.shape
    np.testing.assert_allclose(got, r.astype(np.float32))
    from mrpytools.core.prefs import get_pref
    assert get_pref("interpMethod") == "nearest" and "(nearest by default" in flat
    close_session()
    # AFNI's own format is not read: refused, nothing shown or saved
    brik = os.path.join(scratch_home, "mr_disp_overlay_maps", "stats+orig.BRIK")
    with open(brik, "w") as f:
        f.write("not an image")
    assert run(["disp-overlay", "--save-name", "fromAfni", home, brik]) == 1
    err = capsys.readouterr().err
    assert "not an image mrTools can read" in err and "Nothing was shown or saved" in err
    assert "AFNI's own format (`+orig.BRIK`) is not" in flat


# ----------------------------------------------------------------------------------------------
# where the map goes; closing the window; after it closed
# ----------------------------------------------------------------------------------------------
def test_the_guide_where_the_map_goes_and_closing(scratch_home, headless_ui, monkeypatch):
    """"Where your map goes": a writable window's closing (the last window) saves mrLastView.mat
    with its analyses and maps, and the next window restores them -- the anatomy, and erAnal
    current in Concatenation, which the next map joins (its file unchanged); a read-only
    window's closing saves nothing. A call without a view opens another window (getView's line);
    closing one of several closes only it, saving nothing; File > Quit closes them all. View >
    Remove Analysis leaves the group without one: the next map makes a new mrDispOverlayAnal."""
    from mrpytools.edit.filesave import load_analysis
    from mrpytools.io.anat import load_anat
    subject, home = _session(scratch_home)
    monkeypatch.chdir(scratch_home)
    backend = _backend(monkeypatch)
    _fake_ipython(monkeypatch, "qt")
    flat = T._flat_prose(_guide())
    last_view = os.path.join(home, "mrLastView.mat")
    er_file = os.path.join(home, "Concatenation", "erAnal", "erAnal.mat")
    er_time = os.stat(er_file).st_mtime_ns
    m = np.ones((24, 24, 10))
    # a writable window: the anatomy and erAnal loaded, a map; closing it saves them
    open_session(SESSION, read_only=False)
    w, a = D.mr_disp_overlay(m, 1, "Raw", overlayName="first")
    assert view_get(w, "numBase") == 0 and a.name == "mrDispOverlayAnal"   # (black)
    load_anat(w, "anat_t1.nii")
    view_set(w, "curGroup", "Concatenation")
    load_analysis(w, "erAnal/erAnal.mat")
    backend.close(backend.open()[-1])
    assert backend.saved == [last_view] and not mlr.is_open
    assert "unless the session is read-only, `mrLastView.mat` is saved with the analyses the " \
           "window showed" in flat
    # read-only from now on: the next window restores the anatomy and erAnal, the map joins it
    open_session(SESSION, read_only=True)
    stamp = os.stat(last_view).st_mtime_ns
    w1, a = D.mr_disp_overlay(m, 1, "Concatenation", overlayName="mine")
    assert view_get(w1, "numBase") == 1 and view_get(w1, "curGroup") == 2
    assert a.name == "erAnal" and view_get(w1, "overlayNames") == ["r2", "mine"]
    assert os.stat(er_file).st_mtime_ns == er_time
    # another call without a view: another window; get_mlr_view gives the last one
    w2, a2 = D.mr_disp_overlay(m, 1, "Raw", overlayName="mine")
    assert len(backend.open()) == 2 and D.get_mlr_view() is w2
    assert headless_ui.messages[-1] == "(getView) Multiple figures open, returning last one"
    assert '"(getView) Multiple figures open, returning last one"' in flat
    # View > Remove Analysis: the next map into the group makes a new mrDispOverlayAnal
    view_set(w1, "deleteAnalysis", view_get(w1, "curAnalysis"))
    _, a3 = D.mr_disp_overlay(m, 1, "Concatenation", w1, overlayName="alone")
    assert a3.name == "mrDispOverlayAnal" and view_get(w1, "overlayNames") == ["alone"]
    assert "**View > Remove Analysis**" in flat
    # closing one of several closes only it; File > Quit the rest (read-only: nothing saved)
    backend.close(backend.windows[-2])
    assert mlr.is_open and backend.open() == [backend.windows[-1]]
    backend.quit(backend.windows[-1])
    assert not mlr.is_open and os.stat(last_view).st_mtime_ns == stamp
    assert backend.saved == [last_view]
    # the same in a writable session: one of two closes alone, saving nothing; the last saves
    open_session(SESSION, read_only=False)
    D.mr_disp_overlay(m, 1, "Raw", overlayName="one")
    D.mr_disp_overlay(m, 1, "Raw", overlayName="two")
    backend.close(backend.windows[-2])
    assert mlr.is_open and backend.saved == [last_view]
    assert "Closing one of several windows closes only that one and saves nothing" in flat
    backend.close(backend.windows[-1])
    assert backend.saved == [last_view, last_view] and not mlr.is_open
    assert "**Closing the last window, or File > Quit, ends the session**" in flat


def test_the_guide_after_the_window_closed(scratch_home, headless_ui, monkeypatch):
    """"Before you start": after the read-only window closed, the old ``v`` fails with the errors
    the guide quotes and a view passed in no longer exists; from the home folder a call finds no
    session; "Before you start"'s two lines open it again. A session open read-only makes a call
    that finds no session open open any current folder's session read-only (mrGlobals' warning),
    the same folder again read-only (open_session's); from a session folder in a fresh process the
    call opens it writable -- why IPython starts in the home folder. open_session while a window
    is open closes the session under the window."""
    subject, home = _session(scratch_home)
    monkeypatch.chdir(scratch_home)
    backend = _backend(monkeypatch)
    flat = T._flat_prose(_guide())
    ns = _run_recipe(None, backend, monkeypatch)
    old_v, w = ns["v"], ns["w"]
    backend.close(backend.open()[-1])                         # (the user closes the window)
    assert not mlr.is_open and mlr_module.read_only_folders()
    with pytest.raises(TypeError, match=re.escape(
            "unsupported operand type(s) for +: 'NoneType' and 'int'")):
        eval('list(range(1, view_get(v, "nScans", "Raw") + 1))', ns)
    with pytest.raises(ValueError, match=re.escape("(loadScan) No group Raw")):
        eval('load_scan(v, 1, "Raw")', ns)
    for text in ("TypeError: unsupported operand type(s) for +: 'NoneType' and 'int'",
                 "ValueError: (loadScan) No group Raw"):
        assert f"`{text}`" in flat
    with pytest.raises(ValueError, match=r"The view passed in no longer exists"):
        D.mr_disp_overlay(ns["tsnr"], 1, "Raw", w)
    with pytest.raises(RuntimeError, match=r"No session is open, and the current folder"):
        D.mr_disp_overlay(ns["tsnr"], 1, "Raw")                # (from the home folder)
    _exec(_block_exactly(REOPEN), ns)
    assert mlr.is_open and mlr.read_only and ns["v"] is not old_v
    assert view_get(ns["v"], "nScans", "Raw") == 4
    close_session()
    # once a session closed read-only, an implicit open of any folder is read-only (mrGlobals)
    other = os.path.join(scratch_home, "other")
    shutil.copytree(home, other)
    os.chdir(other)
    headless_ui.calls.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        v = new_view()
    assert v is not None and mlr.read_only and mlr.home_dir == other
    said = [x for x in headless_ui.warnings if x.startswith("(mrGlobals) ")]
    assert len(said) == 1
    (quoted,) = _shown(r'\*\*"(\(mrGlobals\) No session was open: [^"]*)"\*\*', flat)
    for piece in quoted.split("…"):
        assert piece.strip() in said[0], (piece, said[0])
    close_session()
    # ... and through mr_disp_overlay's window: read-only
    _fake_ipython(monkeypatch, "qt")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        D.mr_disp_overlay(ns["tsnr"], 1, "Raw", overlayName="x")
    assert backend.windows[-1].read_only and mlr.home_dir == other
    backend.close(backend.open()[-1])
    assert not os.path.exists(os.path.join(other, "mrLastView.mat"))
    # the folder closed read-only itself: read-only again (open_session's warning)
    os.chdir(home)
    headless_ui.calls.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        new_view()
    assert mlr.read_only and any(x.startswith("(open_session) ") and "was open read-only in this "
                                 "process: opened read-only again" in x
                                 for x in headless_ui.warnings)
    close_session()
    # a fresh process started in a session folder: the call opens that session writable
    mlr_module._read_only_folders.clear()
    v = new_view()
    assert v is not None and not mlr.read_only and mlr.home_dir == home
    close_session()
    assert "start IPython **from a folder outside any session**" in flat
    # open_session while a window is open closes the session under the window
    os.chdir(scratch_home)
    ns = _run_recipe(None, backend, monkeypatch)
    open_session(SESSION, read_only=True)
    assert D.get_mlr_view() is None
    with pytest.raises(ValueError, match=r"The view passed in no longer exists"):
        D.mr_disp_overlay(ns["tsnr"], 1, "Raw", ns["w"])
    assert "While a window is open, do not run `open_session`: it closes the session under the " \
           "window" in flat


def _block_exactly(code):
    found = [(c, n) for c, n in _python_blocks() if c.strip() == code]
    assert len(found) == 1, f"{len(found)} Python blocks of the guide are {code!r}"
    return found[0]


def test_the_guide_script(scratch_home, headless_ui, monkeypatch, capsys):
    """The plain script, in a namespace of its own and without IPython: its call opens the window
    and waits (until the user closes it: the session closed), then goes on. A script's several
    calls: block=False, a call into the window's view, wait_for_windows -- one wait. The table of
    "Where you can call it from", as event_loop_plan decides."""
    subject, home = _session(scratch_home)
    monkeypatch.chdir(scratch_home)
    monkeypatch.delitem(sys.modules, "IPython", raising=False)
    assert D.ipython_state() is None
    backend = _backend(monkeypatch)
    seen = []
    real_wait = backend.wait_for_windows

    def wait():
        v = backend.open()[-1].v
        seen.append((view_get(v, "overlayNames"), [_scan_map(_overlay(v, "tSNR"), s)
                                                   for s in (1, 2, 3, 4)]))
        real_wait()
    backend.wait_for_windows = wait
    capsys.readouterr()
    _exec(_block(SCRIPT), {"__name__": "__main__"})
    assert backend.waits == 1 and len(backend.windows) == 1 and not mlr.is_open
    assert capsys.readouterr().out.strip() == "The window was closed"
    assert seen[0][0] == ["tSNR"] and len(seen[0][1]) == 4
    visual, late, uniform = _regions()
    for m in seen[0][1]:
        _check_tsnr(m, uniform, 119, 120, "tsnr_all_runs.py")
    assert not os.path.exists(os.path.join(home, "mrLastView.mat"))      # (read-only)
    # several calls: the first block=False, the second into the window, then the wait
    open_session(SESSION, read_only=True)
    m = np.ones((24, 24, 10))
    D.mr_disp_overlay(m, 1, "Raw", overlayName="tSNR", block=False)
    D.mr_disp_overlay(m, 1, "Raw", D.get_mlr_view(), overlayName="mean")
    assert backend.waits == 1
    D.wait_for_windows()
    assert backend.waits == 2 and seen[-1][0] == ["tSNR", "mean"] and not mlr.is_open
    for name in ("block=False", "wait_for_windows()"):
        assert f"`{name}`" in _guide()
    assert D.event_loop_plan(None, ipython=None) == D.BLOCK              # script, python prompt
    assert D.event_loop_plan(None, ipython="off") == D.ENABLE            # IPython, Jupyter
    assert D.event_loop_plan(None, ipython="qt") == D.IPYTHON
    assert D.event_loop_plan(False, ipython="off") == D.RETURN           # block=False: no loop
    for block in (None, True, False):                                    # inside mrLoadRet
        assert D.event_loop_plan(block, loop_running=True) == D.RUNNING


def test_load_scan_takes_a_group_name(scratch_home):
    """load_scan(v, scan, "Raw") as with the group's number -- the same data and fields, d.groupNum
    the number (MATLAB's loadScan keeps the name) --; a name the session lacks: '(loadScan) No
    group ...'."""
    from mrpytools.analysis.eventrelated import load_scan
    subject, home = _session(scratch_home)
    open_session(home, read_only=True)
    v = new_view()
    for name, number in (("Raw", 1), ("Concatenation", 2)):
        by_name, by_number = load_scan(v, 1, name), load_scan(v, 1, number)
        np.testing.assert_array_equal(by_name.data, by_number.data)
        assert by_name.groupNum == by_number.groupNum == float(number)
        for field in ("tr", "nFrames", "filename", "filepath", "junkFrames"):
            np.testing.assert_array_equal(np.asarray(getattr(by_name, field)),
                                          np.asarray(getattr(by_number, field)))
    with pytest.raises(ValueError, match=re.escape("(loadScan) No group Nope")):
        load_scan(v, 1, "Nope")
    close_session()


def test_the_guide_colormap_names(scratch_home):
    """The colormaps of grays then colours the guide names are dispoverlay._GRAYS_THEN_COLOURS,
    each made with 0 grays and 256 colours; name(256) would give 256 grays first (and fails for
    bicolorCmap and rygbCmap); other names are name(256)."""
    from mrpytools.core import colormaps as C
    subject, home = _session(scratch_home)
    open_session(home, read_only=True)
    m = np.ones((24, 24, 10))
    flat = T._flat_prose(_guide())
    named = _shown(r"except mrTools' colormaps that begin with grays, ([A-Za-z, ]+?), which "
                   r"are made with no grays and 256 colours", flat)[0]
    names = [x.strip() for x in named.replace(" and ", ", ").split(",")]
    assert sorted(names) == sorted(D._GRAYS_THEN_COLOURS)
    for name in D._GRAYS_THEN_COLOURS:
        _, a = D.mr_disp_overlay(m, 1, "Raw", None, cmap=name, show=False)
        expected = np.asarray(C.COLORMAP_FUNCTIONS[name](0, 256), float)
        assert expected.shape == (256, 3)
        np.testing.assert_array_equal(a.overlays[0].colormap, expected)
        try:
            full = C.eval_colormap(name, 256)
        except NotImplementedError:                       # (no default number of colours)
            assert name in ("bicolorCmap", "rygbCmap")
            continue
        assert full.shape[0] > 256 and np.allclose(full[:256], full[:256, :1])   # (grays first)
    assert "bicolorCmap(256) and rygbCmap(256) fail in MATLAB" in flat
    for name in ("hot", "jet", "gray", "cool", "hotColdCmap"):
        _, a = D.mr_disp_overlay(m, 1, "Raw", None, cmap=name, show=False)
        np.testing.assert_array_equal(a.overlays[0].colormap, C.eval_colormap(name, 256))
    close_session()


# ----------------------------------------------------------------------------------------------
# what the guide names, its links, its commands
# ----------------------------------------------------------------------------------------------
def test_every_python_block_is_run_by_these_tests():
    """Each Python block is the quick start's, a recipe's (each recipe after the quick start and
    its Needs), "Before you start"'s reopening, the plain script or the option strings'; a
    recipe needs only recipes before it."""
    blocks = _python_blocks()
    recipes = _recipes()
    assert list(recipes) == list(RECIPES)
    attributed = [b for _, (_, bs) in recipes.items() for b in bs] + _quick_start_blocks()
    attributed += [_block_exactly(REOPEN), _block(SCRIPT), _block(STRINGS)]
    assert sorted(n for _, n in attributed) == sorted(n for _, n in blocks)
    assert len(_quick_start_blocks()) == 2
    for k, (slug, (needs, own)) in enumerate(recipes.items()):
        assert own, slug
        assert set(needs) <= set(RECIPES[:k]), (slug, needs)
    assert recipes[COND][0] == [CORR] and recipes[EXPORT][0] == [CORR, COND]
    assert recipes[TSNR][0] == [] and recipes[CORR][0] == []


def test_what_the_guide_names_exists():
    """The messages it quotes in bold ("..."; '…' for a number, a name or a path) are in the
    package's code; the menu items it names exist; its option table is mr_disp_overlay's options
    and keywords; the command's flags it names are its parser's; the functions it uses exist."""
    text = _guide()
    flat = T._flat_prose(text)
    constants = T._string_constants()
    quoted = re.findall(r'\*\*"([^"*]+)"\*\*', flat)
    assert len(quoted) >= 12
    for q in quoted:
        for piece in (p.strip() for p in q.split("…")):
            assert any(piece in c for c in constants), f"not in the code: {piece!r}"
    labels = T._menu_labels()
    menus = re.findall(r"\*\*((?:[A-Z][\w ]*\w > )+[^*]*?)\*\*", flat)
    assert len(menus) >= 6
    for path in menus:
        for label in path.split(" > "):
            assert label in labels, f"no menu or menu item {label!r} ({path})"
    # the options: every one of mr_disp_overlay's, by MATLAB's names, and its keywords
    part = text.split("## Every option", 1)[1].split("\n## ", 1)[0]
    rows = re.findall(r"(?m)^\| (\w+) \| (.*?) \|", part)
    assert [name for name, _ in rows if name != "option"] == list(D.OPTIONS)
    keywords = {k for _, kw in rows for k in re.findall(r"`(\w+)`", kw)}
    assert keywords == set(D.OPTIONS) | set(D.KEYWORD_ALIASES)
    for alias, name in D.KEYWORD_ALIASES.items():
        assert any(n == name and f"`{alias}`" in kw for n, kw in rows), alias
    params = inspect.signature(D.mr_disp_overlay).parameters
    for keyword in ("show", "block", "fix_interrogator"):
        assert keyword in params and f"`{keyword}`" in part
    # the command's flags: every one the guide names is its parser's
    parser = argparse.ArgumentParser(prog="mrpytools")
    p = cli._add_disp_overlay_parser(parser.add_subparsers())
    flags = {s for a in p._actions for s in a.option_strings}
    named = set(re.findall(r"(?<![\w-])(--[a-z][a-z-]*)", text))
    assert named <= flags and len(named) >= 12, named - flags
    assert "The exit status is 0 when the window was closed" in flat and "130 for Ctrl-C" in flat
    assert all(s in cli.DISP_OVERLAY_EPILOG for s in ("0 the window was closed", "130 Ctrl-C"))
    # the functions the guide uses and its MATLAB table names
    from mrpytools.analysis.eventrelated import load_scan
    from mrpytools.analysis.glm import make_glm
    from mrpytools.io.session import load_analysis_file
    from mrpytools.render.display import refresh_display
    assert D.mrDispOverlay is D.mr_disp_overlay and D.getMLRView is D.get_mlr_view
    assert callable(load_scan) and callable(load_analysis_file) and callable(refresh_display)
    for name in ("mr_disp_overlay", "get_mlr_view", "wait_for_windows", "load_scan",
                 "get_stimvol", "make_glm", "hrf_double_gamma", "load_analysis_file",
                 "load_analysis", "refresh_display", "load_anat", "configure_logging",
                 "write_png", "open_session", "new_view"):
        assert f"`{name}" in text or f"import {name}" in text or f" {name}(" in text, name
    assert "fix_detrend" in inspect.signature(make_glm).parameters
    assert "precision" in inspect.signature(load_scan).parameters
    assert "Called with fewer than three arguments, `mr_disp_overlay()` prints its full help" \
        in flat
    assert D.mr_disp_overlay(np.ones(2)) == (None, None)


def test_the_guide_in_page_links_lead_to_headings():
    text = _guide()
    slugs = {slug for slug, _, _, _ in _sections(text)}
    links = re.findall(r"\]\(#([^)]+)\)", text)
    assert len(links) >= 13
    for link in links:
        assert link in slugs, f"no heading for #{link}"
    for target in re.findall(r"\]\(((?!#|https?:)[^)]+)\)", text):
        assert os.path.exists(os.path.join(os.path.dirname(GUIDE), target)), target


def _harmless(words):
    """A command cut at a space stays harmless: the tutorials' rule, and for the guide's own
    commands -- `pip` and `pip install` print their usage, `python` alone starts the prompt,
    `python -c` and `python -m` are usage errors. (`mrpytools ...`: the tutorials' rule takes
    every prefix as harmless; the disp-overlay lines are parsed: test below.)"""
    if words[0] in _EXTRA_COMMANDS:
        return True
    return T._harmless_prefix(words)


def _parsed_disp_overlay(argv):
    """mrpytools' disp-overlay arguments as cli.py's parser reads ``argv`` (after 'mrpytools'),
    or None when they do not parse (argparse's usage error: the command does nothing)."""
    parser = argparse.ArgumentParser(prog="mrpytools")
    cli._add_disp_overlay_parser(parser.add_subparsers())
    try:
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            return parser.parse_args(argv)
    except SystemExit:
        return None


def test_the_guide_shell_commands_are_safe(monkeypatch):
    """Every shell line of the guide passes the tutorials' lint (tests/test_tutorials.py
    _check_command: one plain command, nothing quoted -- the install check excepted --,
    mrpytools subcommands that exist), with pip, ipython and python allowed, and stays harmless
    when cut at any space: every prefix of a disp-overlay line that parses has --read-only or
    --save-name (a cut never opens a writable window)."""
    monkeypatch.setattr(T, "_ALLOWED", T._ALLOWED | _EXTRA_COMMANDS)
    commands = T._commands(_guide())
    assert len(commands) >= 9
    made = set()
    lines = [line for line, _ in commands]
    assert lines[:5] == ["source ~/proj/mrPyTools/.venv/bin/activate.csh", "pip install ipython",
                         "rehash", "cd ~", "ipython"]
    assert _IMPORT_CHECK in T._flat_prose(_guide())
    for line, where in commands:
        T._check_command(line, f"mr_disp_overlay.md {where}", made)
        words = shlex.split(line)
        for k in range(1, len(words)):
            assert _harmless(words[:k]), f"{where}: cut after {words[:k]}"
        if words[0] == "pip":
            assert words == ["pip", "install", "ipython"], line
        if words[:2] == ["mrpytools", "disp-overlay"]:
            assert _parsed_disp_overlay(words[1:]) is not None, line
            for k in range(2, len(words) + 1):
                args = _parsed_disp_overlay(words[1:k])
                assert args is None or args.read_only or args.save_name, (where, words[:k])
    # the install check: each prefix is 'python' (the prompt) or a usage error
    words = shlex.split(_IMPORT_CHECK)
    assert words[:2] == ["python", "-c"] and all(_harmless(words[:k]) for k in (1, 2))
    # the check catches a line whose cut opens a writable window
    bad = shlex.split("mrpytools disp-overlay ~/s ~/m.nii --group Concatenation --read-only")
    assert _parsed_disp_overlay(bad[1:4]) is not None
    assert not _parsed_disp_overlay(bad[1:4]).read_only


def test_the_guide_is_linked():
    """README.md's mrDispOverlay section and its list of the docs, the tutorials' index (without
    upsetting test_the_index_lists_every_tutorial) and mr_disp_overlay's help point to it."""
    readme = T._read(README)
    section = readme.split("## mrDispOverlay", 1)[1].split("\n## ", 1)[0]
    assert "(docs/mr_disp_overlay.md)" in section
    assert readme.index("(docs/mr_disp_overlay.md)") < readme.index("## Install")
    index = T._read(os.path.join(T.TUTORIALS, "README.md"))
    assert "(../mr_disp_overlay.md)" in index
    assert "docs/mr_disp_overlay.md" in D.__doc__
    assert "docs/mr_disp_overlay.md" in D.mr_disp_overlay.__doc__


def test_the_guide_figure_needs_no_pyplot():
    """'matplotlib.image does not import pyplot' (which, in IPython, can turn an event loop of
    its own on), in a Python of its own."""
    pytest.importorskip("matplotlib.image")
    out = subprocess.run([sys.executable, "-c", "import sys, matplotlib.image; "
                                                "print('matplotlib.pyplot' in sys.modules)"],
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0 and out.stdout.strip() == "False"
    assert "`matplotlib.image` does not import pyplot" in T._flat_prose(_guide())
