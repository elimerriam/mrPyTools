"""glmPlot against MATLAB: section F of validation/reference_glmv2.mat (``ref.glmPlot``), written by
validation/glmv2_check.m -- MATLAB's glmPlot called as mrInterrogator calls it on three GLM_v2
analyses of the 7T session's Concatenation (a canonical GLM with five contrasts, a 25 s
deconvolution loaded beside it, two HRF components in 'Or' mode), on a voxel and on the two ROIs
the script makes, with what its figures hold and what its controls do (suite 'glmv2' of
tests/_reference.py; every test here skips while the file is missing).

Each case installs the analysis MATLAB made -- recorded cropped to the subset box, padded here
with NaN to the scan's size, as glmAnalysis leaves the voxels outside the box -- into a view on
the session (read only: nothing is saved) with MATLAB's ROIs and r2 clip, runs the port with
``matlab=True`` (MATLAB's numbers where the port fixes them: the ROI standard error without its
1/n, the time series' percent conversion and voxels, the FFT's frequencies) and compares, axes by
axes in the order MATLAB made them, every object's data and look (XData, YData, error-bar deltas,
colours -- MATLAB's SeriesIndex colours --, markers, visibility), the titles, labels, limits and
ticks, the uicontrols' strings and the legends; then the controls: the error-bar popups, the
scale edits, the deconvolution toggles and the time-series figure with its 'Subtract unchecked
EVs' checkbox. Where MATLAB fails (an error recorded by the script) the port's fix is checked to
run instead (docs/differences.md, "GLM_v2: glmPlot").

Tolerances: the plotted numbers come from the same stored estimates; in double ~1e-9 relative
(BLAS order), in single (the defaultPrecision MATLAB stored them in) 1e-5 relative plus 1e-6 of
the largest value. Memory: the padded deconvolution estimates are 120 x 120 x 52 x 4 x 17 values
(200 MB in single, 400 MB in double) while its cases run."""

import numpy as np
import pytest

from _reference import reference
from mrpytools.io.matfile import MatStruct, MatStructArray
from mrpytools.mlab import cell_row
from mrpytools.plot import glmplot as GP

pytestmark = pytest.mark.matlab_reference("glmv2")

SCAN_DIMS = (120, 120, 52)
#: which run each case was made on (and, for withDeconvolution, which is loaded beside it)
CASE_RUNS = {"voxel": ["doubleGamma"], "roiA": ["doubleGamma"], "roisClip": ["doubleGamma"],
             "roiEmpty": ["doubleGamma"], "deconvolution": ["doubleGamma", "deconvolution"],
             "withDeconvolution": ["doubleGamma", "deconvolution"], "derivOr": ["derivOr"]}


# ----------------------------------------------------------------------------------- helpers
@pytest.fixture(scope="module")
def ref():
    r = reference("glmv2")
    if "glmPlot" not in r or r.glmPlot is None:
        pytest.skip("reference_glmv2.mat has no section F (ref.glmPlot): run glmv2_check again")
    if _text(r.glmPlot.get("error")):
        pytest.skip(f"glmv2_check's section F failed: {_text(r.glmPlot.error)[:200]}")
    return r


def _items(x) -> list:
    if x is None:
        return []
    if isinstance(x, MatStructArray):
        return list(x)
    if isinstance(x, MatStruct):
        return [x]
    if isinstance(x, (list, tuple)):
        return list(x)
    if isinstance(x, np.ndarray) and x.dtype == object:
        return list(x.ravel(order="F"))
    return [x]


def _text(x) -> str:
    """A string MATLAB returned; a cell of lines (a two-line title) joined by newlines."""
    if x is None or (isinstance(x, np.ndarray) and x.size == 0):
        return ""
    if isinstance(x, str):
        return x
    return "\n".join(str(e) for e in _items(x))


def _num(x):
    return np.asarray(x, dtype=float)


def _case(ref, name):
    for c in _items(ref.glmPlot.cases):
        if _text(c.name) == name:
            return c
    pytest.skip(f"no glmPlot case '{name}' in the reference")


def _run(ref, name):
    for r in _items(ref.glmPlot.runs):
        if _text(r.name) == name:
            if _text(r.get("error")):
                pytest.skip(f"MATLAB run '{name}' of section F failed: {_text(r.error)[:200]}")
            return r
    pytest.skip(f"no section F run '{name}' in the reference")


def _close(got, want, what, single=False):
    got = np.ravel(_num(got))
    want = np.ravel(_num(want))
    assert got.shape == want.shape, f"{what}: {got.size} values, MATLAB {want.size}"
    gn, wn = np.isnan(got), np.isnan(want)
    assert np.array_equal(gn, wn), f"{what}: NaN at {int((gn != wn).sum())} other places"
    ok = ~gn
    if not ok.any():
        return
    rtol = 1e-5 if single else 1e-9
    atol = (1e-6 * float(np.max(np.abs(want[ok])))) if single else 1e-12
    err = np.abs(got[ok] - want[ok])
    assert np.all(err <= atol + rtol * np.abs(want[ok])), \
        f"{what}: max |difference| {err.max():.3g}"


def _box(r):
    """The run's box (3 x 2, 1-based, inclusive): ref.box for the subset-box runs."""
    return np.asarray(r.get("box"), dtype=float).astype(int).reshape(3, 2) if \
        r.get("box") is not None else None


def _padded(x, box):
    """An array MATLAB's script cropped to the box, padded with NaN to the scan's size."""
    if not isinstance(x, np.ndarray) or x.dtype == object:
        return x
    a = x
    bdims = tuple(int(box[k, 1] - box[k, 0] + 1) for k in range(3))
    if a.ndim < 3 or a.shape[:3] != bdims:
        return x
    dtype = a.dtype if a.dtype.kind == "f" else np.float64
    full = np.full(SCAN_DIMS + a.shape[3:], np.nan, dtype=dtype)
    full[box[0, 0] - 1:box[0, 1], box[1, 0] - 1:box[1, 1], box[2, 0] - 1:box[2, 1]] = a
    return full


def _analysis(r, box):
    """The run's analysis as glmAnalysis installed it: d{1}'s and overlay 1's (r2) cropped arrays
    padded with NaN (the other overlays left out: glmPlot reads only the r2)."""
    an = r.analysis.copy(deep=False)
    d = _items(an.d)[0].copy(deep=False)
    for k in list(d.keys()):
        d[k] = _padded(d[k], box)
    an.d = cell_row([d])
    ov = _items(an.overlays)[0].copy(deep=False)
    ov.data = cell_row([_padded(_items(ov.data)[0], box)])
    an.overlays = MatStructArray([ov])
    an.curOverlay = 1.0
    return an


@pytest.fixture
def view(ref, er_session_dir, monkeypatch):
    """A view on the session's Concatenation scan 1 with MATLAB's two ROIs (nothing saved)."""
    from mrpytools.core import prefs
    from mrpytools.core.mlr import close_session, mlr, open_session
    from mrpytools.core.view import new_view, view_get, view_set
    precision = _text(ref.prefs.get("defaultPrecision")) or "double"
    prefs.set_pref("defaultPrecision", precision)
    monkeypatch.setattr(mlr, "disp", lambda m: None)
    open_session(er_session_dir)
    try:
        v = new_view()
        view_set(v, "curGroup", view_get(v, "groupNum", "Concatenation"))
        view_set(v, "curScan", 1)
        for q in _items(ref.rois):
            view_set(v, "newROI", q.roi)
        yield v
    finally:
        close_session()


def _install(ref, v, case):
    """The case's analyses installed (MATLAB's order), its analysis current, its clip set."""
    from mrpytools.core.validate import isanalysis
    from mrpytools.core.view import view_get, view_set
    box = None
    for name in CASE_RUNS[_text(case.name)]:
        r = _run(ref, name)
        box = _box(r) if _box(r) is not None else np.asarray(ref.box, dtype=int).reshape(3, 2)
        view_set(v, "newAnalysis", isanalysis(_analysis(r, box))[1])
    names = list(view_get(v, "analysisNames"))
    view_set(v, "curAnalysis", names.index(_text(case.analysisName)) + 1)
    clip = np.ravel(_num(case.clip))
    view_set(v, "overlayMin", float(clip[0]), 1)
    view_set(v, "overlayMax", float(clip[1]), 1)
    single = np.asarray(_items(view_get(v, "analysis").d)[0].ehdr).dtype == np.float32
    return single


def _rois(v, case):
    from mrpytools.core.view import view_get
    return [view_get(v, "roi", int(n)) for n in np.ravel(_num(case.roiNums))] \
        if case.get("roiNums") is not None else []


def _plot(ref, v, case, **kw):
    single = _install(ref, v, case)
    vox = [int(t) for t in np.ravel(_num(case.voxel))]
    gp = GP.glm_plot(v, 1, 1, *vox, _rois(v, case), show=False, matlab=True, **kw)
    return gp, single


def _axes_list(gp):
    return [col.axes[k] for col in gp.columns for k in GP.AXES_KINDS if k in col.axes]


def _color(x):
    return tuple(float(c) for c in np.ravel(_num(x))) if not isinstance(x, str) else x


# ---------------------------------------------------------------------------- the comparisons
def _compare_object(o, m, what, single):
    kind = {"line": "line", "errorbar": "errorbar", "bar": "bar"}[_text(m.type)]
    assert o.kind == kind, f"{what}: {o.kind}, MATLAB {kind}"
    assert o.visible == (_text(m.visible) == "on"), f"{what}: visible"
    _close(o.x, m.XData, f"{what} XData", single)
    _close(o.y, m.YData, f"{what} YData", single)
    if kind == "errorbar":
        _close(o.err, m.YNegativeDelta, f"{what} YNegativeDelta", single)
        _close(o.err, m.YPositiveDelta, f"{what} YPositiveDelta", single)
        np.testing.assert_allclose(o.color, _color(m.Color), atol=1e-12, err_msg=what)
    elif kind == "bar":
        np.testing.assert_allclose(o.color, _color(m.FaceColor), atol=1e-12, err_msg=what)
        if "XEndPoints" in m:
            _close(o.x_end, m.XEndPoints, f"{what} XEndPoints")
        if "BarWidth" in m:                     # 0.8, grouped or not (one EV: one series)
            _close(o.width, m.BarWidth, f"{what} BarWidth")
    else:
        np.testing.assert_allclose(o.color, _color(m.Color), atol=1e-12, err_msg=what)
        assert (o.marker or "none") == _text(m.Marker), f"{what}: marker"
        if o.marker:
            # plotEhdr's MarkerFaceColor (the EV's colour) and MarkerEdgeColor ('k'); 'none' for
            # the deconvolution's lines (glmPlot.m:444) -- what the legends show as well
            for mine, prop in ((o.marker_face, "MarkerFaceColor"),
                               (o.marker_edge, "MarkerEdgeColor")):
                if prop not in m:
                    continue
                theirs = _color(m[prop])
                if mine is None:
                    assert theirs == "none", f"{what}: {prop} {theirs}"
                else:
                    np.testing.assert_allclose(mine, theirs, atol=1e-12,
                                               err_msg=f"{what} {prop}")
        if "LineWidth" in m:                    # 2 (DefaultLineLineWidth), the baselines 1
            _close(o.width, m.LineWidth, f"{what} LineWidth")
        if "LineStyle" in m:
            assert o.line_style == _text(m.LineStyle), f"{what}: LineStyle"
    if "SeriesIndex" in m and not isinstance(m.SeriesIndex, str):
        assert o.series_index == int(_num(m.SeriesIndex).ravel()[0]), f"{what}: SeriesIndex"


def _compare_main(gp, main, single):
    assert gp.name == _text(main.name)
    m_axes = _items(main.axes)
    p_axes = _axes_list(gp)
    assert len(p_axes) == len(m_axes), f"{len(p_axes)} axes, MATLAB {len(m_axes)}"
    for a, m in zip(p_axes, m_axes):
        what = f"axes {a.tag}"
        assert a.title == _text(m.title), f"{what}: title"
        assert a.xlabel == _text(m.xlabel), f"{what}: xlabel"
        assert a.ylabel == _text(m.ylabel), f"{what}: ylabel"
        if a.xlim is not None:
            _close(a.xlim, m.xlim, f"{what} XLim", single)
        if a.ylim is not None:
            _close(a.ylim, m.ylim, f"{what} YLim", single)
        if a.xticks is not None:
            assert list(np.ravel(_num(m.xtick)) if m.xtick is not None else []) == \
                [float(t) for t in a.xticks], f"{what}: XTick"
        np.testing.assert_allclose(a.color_order, _num(m.colorOrder), atol=1e-12)
        kids = _items(m.children)
        assert len(a.objects) == len(kids), f"{what}: {len(a.objects)} objects, MATLAB " \
                                            f"{len(kids)}"
        for k, (o, mk) in enumerate(zip(a.objects, kids)):
            _compare_object(o, mk, f"{what} object {k + 1}", single)
    # the uicontrols: per column its popup, its scale edits (max, min of each axes), its button
    m_ctl = _items(main.uicontrols)
    p_ctl = []
    for col in gp.columns:
        p_ctl.append(("popupmenu", col.options))
        for kind in GP.AXES_KINDS:
            for which in ("max", "min"):
                if (kind, which) in col.scale_text:
                    p_ctl.append(("edit", col.scale_text[(kind, which)]))
        p_ctl.append(("pushbutton", col.button))
    if gp.has_toggles:
        p_ctl += [("pushbutton", "Show deconvoluted HDR"), ("pushbutton", "Hide estimated HDR")]
    assert [s for s, _ in p_ctl] == [_text(c.style) for c in m_ctl]
    for (style, value), c in zip(p_ctl, m_ctl):
        if style == "popupmenu":
            assert value == [str(s) for s in _items(c.string)]
        elif style == "edit":
            # num2str's text of limits computed in MATLAB's precision: compared as numbers
            np.testing.assert_allclose(float(value), float(_text(c.string)), rtol=1e-4)
        else:
            assert value == _text(c.string)
    # the legends of the voxel column
    leg = [p for p in gp.spec().panels if p.tag.startswith("legend")]
    m_leg = _items(main.legends)
    assert len(leg) == len(m_leg)
    for p, m in zip(leg, m_leg):
        assert [t.label for t in p.traces] == [str(s) for s in _items(m.string)]


def _state(gp, state, what, single):
    """MATLAB's figure state after an action against the port's: every object's visibility,
    every axes' YLim."""
    for a, vis, ylim in zip(_axes_list(gp), _items(state.visible), np.atleast_2d(_num(state.ylim))):
        got = [o.visible for o in a.objects]
        assert got == [bool(x) for x in np.ravel(np.asarray(vis))], f"{what}: {a.tag} visible"
        if a.ylim is not None:
            _close(a.ylim, ylim, f"{what}: {a.tag} YLim", single)


# ==============================================================================================
# the figures
# ==============================================================================================
@pytest.mark.parametrize("name", ["voxel", "roiA", "roisClip", "deconvolution",
                                  "withDeconvolution"])
def test_glm_plot_figure_matches_matlab(ref, view, name):
    case = _case(ref, name)
    if _text(case.error) or case.get("main") is None:
        pytest.skip(f"MATLAB's glmPlot failed in case {name}: {_text(case.error)[:200]}")
    gp, single = _plot(ref, view, case)
    _compare_main(gp, case.main, single)


def test_roi_without_voxel_in_the_clip(ref, view):
    """MATLAB either draws the column with the voxel's stale title (its loop never runs) or
    errors in getEstimates' reshape of no voxel; the port titles it 'ROI name (n=0/N)'."""
    case = _case(ref, "roiEmpty")
    gp, single = _plot(ref, view, case)
    if _text(case.error) or case.get("main") is None:
        assert gp.columns[1].n_voxels == 0
    else:
        _compare_main(gp, case.main, single)
    fixed = GP.glm_plot(view, 1, 1, *[int(t) for t in np.ravel(_num(case.voxel))],
                        _rois(view, case), show=False)
    assert fixed.columns[1].title[0].endswith("(n=0/%i)" % fixed.columns[1].n_total)


def test_two_components_fail_in_matlab_and_draw_here(ref, view):
    """derivOr (two HRF components): MATLAB's plotBetas makes an error bar object per component
    and glmPlot stores the two into four slots -- MATLAB stops; the port draws an error bar per
    bar at its centre."""
    case = _case(ref, "derivOr")
    assert _text(case.error), "MATLAB's glmPlot ran on two components: compare the figure"
    with pytest.raises(GP.MatlabError):
        _plot(ref, view, case)
    gp = GP.glm_plot(view, 1, 1, *[int(t) for t in np.ravel(_num(case.voxel))], [],
                     show=False)
    bars = [o for o in gp.columns[0].axes["betas"].objects if o.kind == "bar" and o.visible]
    ebs = [o for o in gp.columns[0].axes["betas"].objects if o.kind == "errorbar" and o.visible]
    assert len(bars) == len(ebs) == 4
    for b, e in zip(bars, ebs):
        np.testing.assert_allclose(e.x, b.x_end)


# ==============================================================================================
# the controls
# ==============================================================================================
def _actions(case, prefix):
    return [a for a in _items(case.get("actions")) if _text(a.name).startswith(prefix)]


def test_error_bar_popups(ref, view):
    """An ROI's popup shows each choice's error bars (makeVisible); the voxel's fails in MATLAB
    (its handle array holds zeros) -- the port's works."""
    case = _case(ref, "roiA")
    gp, single = _plot(ref, view, case)
    acts = _actions(case, "roiPopup")
    assert acts, "no popup action recorded"
    for a in acts:
        assert not _text(a.error), _text(a.error)
        gp.make_visible(1, int(_num(a.value).ravel()[0]))
        _state(gp, a.state, f"roi popup {int(_num(a.value).ravel()[0])}", single)
    vcase = _case(ref, "voxel")
    vacts = _actions(vcase, "voxelPopup")
    if vacts and _text(vacts[0].error):
        gpv, _ = _plot(ref, view, vcase)
        gpv.make_visible(0, 2)                          # 'No error bars'
        assert not any(o.visible for o in gpv.columns[0].ste_objects[1])


def test_scale_edits(ref, view):
    case = _case(ref, "voxel")
    gp, single = _plot(ref, view, case)
    for a in _actions(case, "scale"):
        assert not _text(a.error), _text(a.error)
        which = _text(a.name).split(":")[1]
        assert gp.change_scale(0, "hdr", which, _text(a.value))
        _state(gp, a.state, _text(a.name), single)


def test_deconvolution_toggles(ref, view):
    case = _case(ref, "withDeconvolution")
    gp, single = _plot(ref, view, case)
    assert gp.has_toggles
    shown = {"Show deconvoluted HDR": False, "Hide estimated HDR": True}
    for a in _actions(case, ""):
        assert not _text(a.error), _text(a.error)
        name = _text(a.name)
        key = "Show deconvoluted HDR" if "deconvoluted" in name else "Hide estimated HDR"
        shown[key] = not shown[key]
        if key == "Show deconvoluted HDR":
            gp.toggle_deconvolution(shown[key])
        else:
            gp.toggle_estimated(shown[key])
        _state(gp, a.state, name, single)
        # MATLAB's button names what a press does next
        labels = [str(s) for s in _items(a.state.buttons)][-2:]
        assert labels == [("Hide" if gp.show_deconvolution else "Show") + " deconvoluted HDR",
                          ("Hide" if gp.show_estimated else "Show") + " estimated HDR"]


# ==============================================================================================
# the time-series figure
# ==============================================================================================
@pytest.mark.parametrize("name", ["voxel", "roiA", "deconvolution"])
def test_time_series_figure(ref, view, name):
    """eventRelatedPlotTSeries: the actual time series (MATLAB's percent conversion with every
    frame, the percent of the ROI's mean series over its voxels with data), the stimuli, the
    model, the FFTs (MATLAB's frequencies one bin on), the legend. MATLAB (R2014b and later) then
    fails to make the EV checkboxes (findobj on the legend finds no text): its 'Subtract' box
    unchecked shows the series, checked the residuals of the whole model; the port's EV
    checkboxes are checked in test_glmplot.py. Should MATLAB's callback stop earlier -- e.g. at
    ``legendString(h>0)`` (glmPlot.m:560), which needs plotStims' hStims to be a double array,
    while plotStims creates it from its first patch (a Patch: a graphics array) unless that
    pattern holds several EVs -- what it drew is compared, the port's figure is checked to draw,
    and MATLAB's error is reported (a skip when no figure got past it)."""
    case = _case(ref, name)
    gp, single = _plot(ref, view, case)
    tss = _items(case.get("tseries"))
    assert tss, "no time-series figure recorded"
    stopped = []
    for k, t in enumerate(tss):
        col = next(i for i, c in enumerate(gp.columns) if c.button == _text(t.button))
        tp = gp.plot_time_series(col, show=False)
        err = _text(t.error)
        fig = t.figure
        if fig is None or not _items(fig.get("axes")):
            # MATLAB's callback stopped before making its axes (glmPlot.m:526): the port draws
            assert err, f"{_text(t.button)}: MATLAB made no axes and recorded no error"
            assert tp.actual.size and np.isfinite(tp.actual).any()
            stopped.append(f"{_text(t.button)}: {err[:200]}")
            continue
        assert tp.title == _text(fig.name)
        ts_ax, fft_ax = _items(fig.axes)[:2]
        lines = [o for o in _items(ts_ax.children) if _text(o.type) == "line"]
        patches = [o for o in _items(ts_ax.children) if _text(o.type) == "patch"]
        assert len(patches) == len(tp.stims.patches)
        # the run transitions (dotted), the baseline, the actual series, the model
        n_tr = len(tp.stims.transitions)
        _close([float(_num(o.XData).ravel()[0]) for o in lines[:n_tr]], tp.stims.transitions,
               "run transitions")
        legends = _items(fig.legends)
        if len(lines) < n_tr + 2 or not legends:
            # MATLAB stopped after plotStims -- e.g. at legendString(h>0) (glmPlot.m:560), which
            # needs hStims to be a double array -- before the series or the legend: what it drew
            # (patches, transitions) is compared, the port draws the rest
            assert err, (f"{_text(t.button)}: MATLAB drew {len(lines)} lines and "
                         f"{len(legends)} legends and recorded no error")
            assert tp.actual.size and np.isfinite(tp.actual).any()
            stopped.append(f"{_text(t.button)}: {err[:200]}")
            continue
        base, actual = lines[n_tr], lines[n_tr + 1]
        _close(base.YData, np.zeros(tp.time.size), "baseline")
        _close(actual.XData, tp.time, "time", single)
        _close(actual.YData, tp.actual, "actual time series", single=True)
        if tp.has_model:
            _close(lines[n_tr + 2].YData, tp.model, "model time series", single)
        _close(ts_ax.xlim, tp.xlim, "time-series XLim")
        _close(ts_ax.ylim, tp.ylim, "time-series YLim", single=True)
        f_lines = [o for o in _items(fft_ax.children) if _text(o.type) == "line"]
        _close(f_lines[0].XData, tp.frequencies, "FFT frequencies")
        _close(f_lines[0].YData, tp.fft_half(tp.actual), "actual FFT", single=True)
        assert [str(s) for s in _items(legends[0].string)] == tp.legend_strings
        # the callback's error and what its controls did
        panels = _items(fig.uipanels)
        ev_boxes = _items(panels[0].controls) if panels else []
        if _text(t.error):
            assert not ev_boxes
        for a in _items(t.actions):
            if _text(a.name) != GP.SUBTRACT:
                continue
            ys = _items(_items(a.lines)[0])
            got = ys[n_tr + 1]
            on = bool(_num(a.value).ravel()[0])
            if not on or ev_boxes:
                tp.callback({lab: 1 for lab in tp.ev_labels} | {GP.SUBTRACT: int(on)})
                _close(got, tp.actual, f"Subtract {int(on)}", single=True)
            else:
                # no EV checkbox: MATLAB's plotModelTSeries subtracts the whole model
                _close(got, tp.actual0 - tp.model0, "Subtract 1 without EV checkboxes",
                       single=True)
    if stopped and len(stopped) == len(tss):
        # (the port's figures were checked to draw; nothing of MATLAB's series to compare)
        pytest.skip("MATLAB's time-series callback stopped before drawing the series: "
                    + "; ".join(stopped))
