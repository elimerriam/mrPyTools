"""Helpers of tutorial 7's tests (docs/tutorials/07_prf.md: tests/test_tutorial_prf.py, the core
path, and tests/test_tutorial_prf_further.py, its "Going further").

* :func:`built_session` -- tutorial 6's session as its own test builds it (tests/
  test_tutorial_retinotopy.py ``_session``: tutorials 1-3 on tests/_tutorial_data.py
  RetinotopySubject) plus tutorial 6 itself: its shell lines (the other three stimfiles copied into
  Etc), its script of steps 1, 3 and 4 (corAnal of the runs and of the two averages) and the
  script of its step 7 (the analysis 'retinotopy': polar angle and eccentricity from the phases),
  in a scratch HOME made for the test module (:class:`ModuleHome`: '~' in the tutorials' code).
* :func:`draw_regions` -- the Qt-free equivalent of step 3's drawing: ROI > Create > Polygon and
  ROI > Add > Polygon go through roi/draw.py draw_roi with the polygon's corners in the slice's
  image coordinates; the polygons here are the rectangles a voxel outside each region all round.
* :class:`Dialogs` -- scripted answers for ``mlr.ui``'s dialogs (titles checked in order; a
  callback per title for the buttons a reader presses inside a dialog: Display stimulus).
* :func:`exec_read_only` -- one of the tutorial's reading scripts, which open the session
  read-only: nothing in the session folder changes, and the folder's read-only record is cleared
  afterwards (each script runs in a Python of its own; the tests run them in one process).
* Transcriptions of what the fit sees: :func:`processed` (concatTSeries' processing of runs,
  test_tutorials' transcription of concatTSeries.m / eventRelatedHighpass.m), :func:`fit_series`
  (the driver's per-voxel fits -- analysis/prf/pool.py ``fit_task`` in its process pool --
  of given series with an analysis' stimulus, settings and prefit), :func:`parameter_sd` (the
  linearized standard deviations of the fitted parameters for a given noise level, from the
  model's Jacobian), :func:`null_r2` (the fits the analysis' fit gives series of noise processed
  as the concatenation processes the data).
"""

import contextlib
import os

import numpy as np
import pytest

import test_tutorial_retinotopy as R
import test_tutorials as T
from _tutorial_data import RET_EPI_SHAPE, RET_FRAMES, RET_JUNK, RET_TR

PRF = os.path.join(T.TUTORIALS, "07_prf.md")
HOME = "~/data/s012320261204"
#: the slice step 3 draws on (axial, 1-based) and its two polygons: the 1-based scan x and y ranges
#: of each, a voxel outside each hemisphere's responding block all round
SLICE = 9
REGIONS = ((6, 13, 9, 16), (16, 23, 9, 16))
#: the slice "Continuing an analysis" adds
SLICE_ADDED = 10
#: the voxel step 6 clicks (scan coordinates, 1-based): the left block's 4th column, 3rd row
VOXEL = (10, 12, 9)
#: the r2 cutoff of the tutorial's scripts and of step 5's threshold
CUTOFF = 0.1
N_KEPT = RET_FRAMES - RET_JUNK
#: concatTSeries' high-pass filter of each run (its default cutoff, 0.01 Hz)
FILTERS = [T._hipass(N_KEPT, RET_TR, 0.01)] * 4


def text():
    return T._read(PRF)


def flat():
    return T._flat_prose(text())


def block(marker):
    return T._python_block(PRF, marker)


# ----------------------------------------------------------------------------------------------
# the session
# ----------------------------------------------------------------------------------------------
class ModuleHome:
    """A scratch HOME for a test module, as tests/test_tutorials.py's ``scratch_home`` makes one
    for a test: the reader's DICOM and stimfile folders, a preferences file of its own; the
    environment put back on :meth:`close`."""

    def __init__(self, root):
        from mrpytools.core import prefs
        from mrpytools.io import matfile
        from mrpytools.io.matfile import MatStruct
        self.root = str(root)
        self.home = os.path.join(self.root, "home")
        os.makedirs(os.path.join(self.home, "scans", "s0123_dicom"))
        os.makedirs(os.path.join(self.home, "stimfiles"))
        matfile.savemat(os.path.join(self.home, "stimfiles", "261204_stim01.mat"),
                        {"myscreen": MatStruct(volnum=168.0, starttime="04-Dec-2026 15:02:11",
                                               endtime="04-Dec-2026 15:06:24")})
        self.mp = pytest.MonkeyPatch()
        self.mp.setenv("HOME", self.home)
        self.mp.setenv("MRPY_MRDEFAULTS", os.path.join(self.root, "mrDefaults.mat"))
        prefs.reload_prefs()

    def close(self):
        from mrpytools.core import prefs
        from mrpytools.core.mlr import mlr
        from mrpytools.core.ui import reset_logging
        mlr.reset()
        self.mp.undo()
        prefs.reload_prefs()
        reset_logging()


def built_session(home):
    """Tutorials 1-3 and 6 on the retinotopy subject (the module docstring) in the scratch HOME
    ``home``. Returns (subject, session folder)."""
    subject, folder = R._session(home)
    ran = T._run_shell(R._text(), home, None)
    assert [line.split()[0] for line in ran] == ["cp"] * 3
    T._exec_block(R.RETINOTOPY, R._block("average_tseries"))
    T._exec_block(R.RETINOTOPY, R._block("mr_disp_overlay"))
    return subject, folder


@contextlib.contextmanager
def registry_kept():
    """The analysis registry as it was, after the block (the module fixtures register the pRFv2
    plugin, which tests/conftest.py's per-test snapshot would otherwise keep for later modules)."""
    from mrpytools.plugins import registry
    state = registry.snapshot()
    try:
        yield
    finally:
        registry.restore(state)


def register_prf_plugin():
    """The pRFv2 plugin's registrations (the window loads the plugin at its start: Analysis >
    pRF Analysis (v2), pRFPlot, pRFFit, pRFMergeParams). Imported once per process, so registered
    again here: the registry is restored after every test."""
    from mrpytools.plugins import pRFv2
    pRFv2.register()


# ----------------------------------------------------------------------------------------------
# the window's steps, Qt-free
# ----------------------------------------------------------------------------------------------
def polygon(base_coords, x0, x1, y0, y1):
    """The corners (x = column, y = row: the image's axes units, pixel centres at integers) of the
    rectangle that covers the scan voxels x0..x1, y0..y1 (1-based) of the displayed slice."""
    X, Y = base_coords[..., 0], base_coords[..., 1]
    rows, cols = np.nonzero((X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1))
    assert rows.size == (x1 - x0 + 1) * (y1 - y0 + 1), "the region is not on the slice"
    r0, r1, c0, c1 = rows.min() + 1, rows.max() + 1, cols.min() + 1, cols.max() + 1
    return [(c0 - 0.5, r0 - 0.5), (c1 + 0.5, r0 - 0.5), (c1 + 0.5, r1 + 0.5),
            (c0 - 0.5, r1 + 0.5)]


def draw_regions(v, slice_num, regions):
    """Step 3 on axial slice ``slice_num`` of the current base: a polygon around each region
    (ROI > Create > Polygon draws into the ROI new_roi made; ROI > Add > Polygon adds), as the
    window's polygon tool passes its clicks to draw_roi."""
    from mrpytools.core.view import view_get, view_set
    from mrpytools.render.display import refresh_display
    from mrpytools.roi.draw import draw_roi
    view_set(v, "sliceOrientation", "axial")
    view_set(v, "curSlice", slice_num)
    refresh_display(v)
    base_coords = np.asarray(view_get(v, "cursliceBaseCoords"), float)
    for region in regions:
        assert draw_roi(v, "polygon", points=polygon(base_coords, *region))


def region_voxels(slices, regions):
    """The scan voxels (0-based x, y, z tuples) the polygons cover on ``slices``."""
    return {(x - 1, y - 1, s - 1) for s in slices for (x0, x1, y0, y1) in regions
            for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)}


class Dialogs:
    """Scripted answers for ``mlr.ui``'s dialogs: (title, answer) in the order the dialogs must
    come -- a dict of fields on top of the dialog's defaults -- and the lists' answers (title,
    chosen numbers). ``pressed``: {title: callback(values)}, called with the dialog's values
    before it returns (a button the reader presses in it, e.g. Display stimulus). Records each
    dialog's (title, paramsInfo) and each list's (title, items)."""

    def __init__(self, ui, answers, lists=(), pressed=None):
        self.answers, self.lists, self.seen, self.list_seen = list(answers), list(lists), [], []
        self.pressed = dict(pressed or {})
        self.ui = ui
        ui.params_dialog = self.params_dialog
        ui.select_from_list = self.select_from_list

    def params_dialog(self, title, info, defaults=None, **kwargs):
        from mrpytools.core.paramsinfo import defaults_of, note_dialog_end, parse_params_info
        assert self.answers, f"unexpected dialog {title!r}"
        want, answer = self.answers.pop(0)
        assert title == want, f"dialog {title!r} where the tutorial has {want!r}"
        self.seen.append((title, info))
        values = defaults_of(parse_params_info(info))
        values.update(defaults or {})
        values.update(answer or {})
        if title in self.pressed:
            self.pressed[title](values)
        note_dialog_end("ok")
        return values

    def select_from_list(self, title, items, preselected=None, **kwargs):
        assert self.lists, f"unexpected list {title!r}"
        want, chosen = self.lists.pop(0)
        assert title == want, f"list {title!r} where the tutorial has {want!r}"
        self.list_seen.append((title, list(items), list(preselected or [])))
        return chosen

    def done(self):
        for name in ("params_dialog", "select_from_list"):
            self.ui.__dict__.pop(name, None)
        assert not self.answers and not self.lists, (self.answers, self.lists)


def exec_read_only(marker, folder):
    """Run the tutorial's Python block holding ``marker``, one that opens the session read-only:
    nothing in ``folder`` changes (tests/test_tutorial_retinotopy.py ``_folder_snapshot``), the
    folder is remembered read-only (the block opened it so), and the record is cleared (each
    script runs in a Python of its own, where it is not remembered). Returns the block's names."""
    from mrpytools.core import mlr as mlr_module
    before = R._folder_snapshot(folder)
    ns = T._exec_block(PRF, block(marker))
    assert R._folder_snapshot(folder) == before
    assert mlr_module.read_only_folders() == [os.path.realpath(folder)]
    mlr_module._read_only_folders.clear()
    return ns


# ----------------------------------------------------------------------------------------------
# what the fit sees, and fits of given series
# ----------------------------------------------------------------------------------------------
def processed(series, voxels):
    """concatTSeries' processing (T._concat_runs: junk frames dropped, the slope taken out, the
    high-pass filter, each run divided by its mean, the runs joined) of the runs ``series``
    (x, y, z, frames each) at ``voxels`` (0-based (x, y, z) arrays): voxels x 640."""
    x, y, z = voxels
    return T._concat_runs([np.asarray(s, float)[x, y, z] for s in series], FILTERS, RET_JUNK)


def processed_means(series, voxels):
    """Each run's mean after the slope and the filter, before the division by it (voxels x
    runs): what one unit of the concatenation is in the run's raw units."""
    x, y, z = voxels
    out = []
    for s, f in zip(series, FILTERS):
        raw = T._detrend(np.asarray(s, float)[x, y, z][:, RET_JUNK:])
        out.append(np.real(np.fft.ifft(np.fft.fft(raw, axis=-1) * f, axis=-1)).mean(axis=-1))
    return np.stack(out, axis=1)


class AnalysisFit:
    """An analysis' fit, for series of one's own: the driver's static data (the stimulus operator,
    the first call's prefit, concatInfo and paramsInfo, the settings) -- driver.compute_prf's,
    for the scan's analysis ``a`` with fits ``d`` (tests check that it gives the analysis' own
    fits of its voxels, bit for bit). ``matlab``: the workers' MATLAB switch (pRF's
    ``matlab=True``) with the prefit as the default rules make it: for a prefit-only fit only its
    r2 rule then differs (MATLAB's maxr^2) -- a nonlinear fit would take MATLAB's junk frames
    too, whose model of this session is NaN."""

    def __init__(self, a, d, settings=None, matlab=False):
        from mrpytools.analysis.prf import driver as D
        from mrpytools.analysis.prf import models as M
        from mrpytools.analysis.prf.fit import pRFFit
        fp = D._compute_fit_params(a.params)
        for k, val in (settings or {}).items():
            fp[k] = val
        stim = list(np.ravel(d.stim)) if isinstance(d.stim, np.ndarray) else list(d.stim)
        self.op = M.prepare_stim(stim)
        self.fp = fp
        self.matlab = bool(matlab)
        quiet = lambda *_a, **_k: None                   # noqa: E731
        self.first = pRFFit(None, 1, [], [], [], stim=self.op, concatInfo=d.concatInfo,
                            concatInfoIsOwn=True, fitTypeParams=fp, returnPrefit=True,
                            framePeriod=RET_TR, junkFrames=0.0, paramsInfo=d.paramsInfo,
                            disp=quiet, warn=quiet)
        self.model = M.prf_model_name(str(fp.rfType))

    def static(self, n):
        from mrpytools.analysis.prf.pool import FitStatic
        return FitStatic(stim=self.op, concat_info=self.first.concatInfo,
                         prefit=self.first.prefit, params_info=self.first.paramsInfo,
                         fit_type_params=self.fp, frame_period=RET_TR, junk_frames=0.0, scan=1,
                         group_name="Concatenation", n=int(n), matlab=self.matlab,
                         model=self.model, literal_power=False, double=False, lean=True)

    def fit(self, series, n_workers=2):
        """The fits of the rows of ``series`` (voxels x frames), as the driver fits a voxel:
        (params (voxels x parameters), r2), in the rows' order."""
        from mrpytools.analysis.prf import driver as D
        series = np.asarray(series, float)
        n = series.shape[0]
        tasks = []
        for c in range(0, n, D.CHUNK_VOXELS):
            idx = np.arange(c, min(c + D.CHUNK_VOXELS, n))
            ones = np.ones(idx.size)
            tasks.append((idx, ones, ones, ones, series[idx]))
        results = D.fit_pool(self.static(n), tasks, n_workers, cancelled=lambda: False)
        fits = [one for out, _msgs in results for one in out]
        assert len(fits) == n and all(f is not None for f in fits)
        return np.array([f.params for f in fits]), np.array([f.r2 for f in fits])

    def model_response(self, params, series):
        """pRFFit's getModelResponse: the model with ``params``, filtered as the concatenation
        filtered the data and scaled to ``series`` (scaleAndOffset)."""
        from mrpytools.analysis.prf.fit import pRFFit
        quiet = lambda *_a, **_k: None                   # noqa: E731
        f = pRFFit(None, 1, 1.0, 1.0, 1.0, stim=self.op, getModelResponse=1,
                   params=np.asarray(params, float).reshape(1, -1),
                   concatInfo=self.first.concatInfo, fitTypeParams=self.fp,
                   paramsInfo=self.first.paramsInfo, tSeries=np.asarray(series).reshape(-1, 1),
                   framePeriod=RET_TR, junkFrames=0.0, disp=quiet, warn=quiet)
        return np.ravel(f.modelResponse)


def parameter_sd(fit, params, series, sigma):
    """The linearized standard deviations of the fitted x, y and sigma for white noise of SD
    ``sigma`` per frame (in the series' units) added to ``series``: the fit maximizes the
    correlation of the model with the series, i.e. least squares with a free scale and offset, so
    to first order the parameters' covariance is ``sigma^2 * inv(J'J)`` restricted to them, J the
    Jacobian of the scaled model with the scale and offset columns (``[dm/dtheta, m, 1]``;
    getModelResponse rescales at each point, which only adds multiples of m and 1 to the theta
    columns: the theta block of the inverse does not change). Noise whose covariance is at most
    sigma^2 I (the concatenation's processing of white noise: a projection and a filter of gain
    at most 1) gives at most these SDs."""
    theta = np.asarray(params, float)
    m0 = fit.model_response(theta, series)
    cols = []
    for j in range(3):
        h = 1e-4 * max(1.0, abs(theta[j]))
        up, down = theta.copy(), theta.copy()
        up[j] += h
        down[j] -= h
        cols.append((fit.model_response(up, series) - fit.model_response(down, series)) / (2 * h))
    J = np.column_stack(cols + [m0, np.ones_like(m0)])
    return sigma * np.sqrt(np.diag(np.linalg.inv(J.T @ J))[:3])


def null_r2(fit, rho, seed, n=200, n_workers=2):
    """The fits of the analysis' fit (``fit``: :class:`AnalysisFit`) of ``n`` voxels without a
    response: Gaussian noise of SD 1 around a baseline of 120 in the four runs' 672 frames --
    independent from frame to frame (``rho`` 0) or AR(1) with correlation ``rho`` between
    neighbouring frames (stationary, SD 1) --, processed as the concatenation processes the data.
    A fixed seed. Returns (params (voxels x parameters), r2)."""
    rng = np.random.default_rng(seed)
    e = rng.normal(size=(n, 4 * RET_FRAMES))
    if rho:
        x = np.empty_like(e)
        x[:, 0] = e[:, 0]
        for t in range(1, e.shape[1]):
            x[:, t] = rho * x[:, t - 1] + np.sqrt(1 - rho ** 2) * e[:, t]
        e = x
    runs = [120 + e[:, k * RET_FRAMES:(k + 1) * RET_FRAMES] for k in range(4)]
    series = T._concat_runs(runs, FILTERS, RET_JUNK)
    return fit.fit(series, n_workers)


def truth_of(subject, voxels):
    """The subject's (x, y, sigma) at ``voxels`` (0-based (x, y, z) arrays; voxels without a pRF
    NaN) and a mask of those with one."""
    index = {tuple(t): k for k, t in enumerate(subject.voxels.tolist())}
    keys = list(zip(*(np.asarray(c).tolist() for c in voxels)))
    out = np.full((len(keys), 3), np.nan)
    has = np.zeros(len(keys), bool)
    for i, key in enumerate(keys):
        if key in index:
            out[i] = subject.truth[index[key]]
            has[i] = True
    return out, has


def analysis_voxels(d):
    """The voxels of a scan's fits ``d`` (0-based x, y, z arrays, in d.params' order)."""
    lin = np.ravel(np.asarray(d.linearCoords, float)).astype(int) - 1
    return np.unravel_index(lin, RET_EPI_SHAPE, order="F")


def flat_prediction(params, edge, pixel):
    """Whether a Gaussian pRF (x, y, sigma) predicts a flat time course on this stimulus -- the
    fit's r2 then NaN ("If something goes wrong"): a pRF a few of its widths outside the stimulus'
    disc of radius ``edge``, or narrower than half a stimulus pixel (``pixel`` wide)."""
    x, y, sigma = (float(c) for c in np.asarray(params, float)[:3])
    return np.hypot(x, y) - 4 * abs(sigma) > edge or abs(sigma) < pixel / 2


def mann_whitney_z(a, b):
    """The Mann-Whitney U statistic of samples ``a`` and ``b`` (continuous: no ties) as a z
    value, U's normal approximation: mean m n / 2, variance m n (m + n + 1) / 12."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    m, n = a.size, b.size
    ranks = np.empty(m + n)
    ranks[np.argsort(np.concatenate([a, b]), kind="stable")] = np.arange(1, m + n + 1)
    u = ranks[:m].sum() - m * (m + 1) / 2
    return (u - m * n / 2) / np.sqrt(m * n * (m + n + 1) / 12)
