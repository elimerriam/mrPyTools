"""analysis/prf/gui.py (pRFGUI.m), plot/prfplot.py (pRFPlot.m) and plugins/pRFv2.py: the dialog's
rows and defaults, the continue dialog, the read-only display, Display HDR / Display stimulus,
the plugin's registrations and the interrogator's figure -- Qt-free (a mini session cut from
the 7T retinotopy session in tmp_path; the real session is only read)."""

import numpy as np
import pytest

from mrpytools.analysis.prf import driver as D
from mrpytools.analysis.prf import gui as G
from mrpytools.analysis.prf import stimulus as S
from mrpytools.core.mlr import close_session, mlr
from mrpytools.core.view import view_get, view_set
from mrpytools.io.matfile import MatStruct
from test_prf_driver import _add_roi, make_mini_session, quick_params


@pytest.fixture(autouse=True)
def _clean():
    S.clear_stim_cache()
    yield
    S.clear_stim_cache()
    close_session()


@pytest.fixture
def mini(tmp_path, prf_session_dir):
    return make_mini_session(str(tmp_path / "s"), prf_session_dir, scans=(1, 2))


def test_default_params_and_split(mini):
    """pRFGUI's defaults (mrParamsDefault): the top fields -- MATLAB's and mrPyTools'
    numWorkers --, scanNum, and pRFFit holding the rows from rfType on -- with its empty
    paramInfo (pRFGUI.m:195-196) --, in MATLAB's orders and values; the HRF rows contingent on
    diffOfGamma are [] while it is off."""
    from mrpytools.core import cpus
    p = G.pRFGUI(v=mini, defaultParams=1, scanList=[2])
    assert list(p.keys()) == ["groupName", "saveName", "restrict", "numWorkers", "paramInfo",
                              "scanNum", "pRFFit"]
    assert p.groupName == "Raw" and p.saveName == "pRF" and p.restrict == "None"
    assert p.numWorkers == float(cpus.cpu_info().usable)       # (no preference: every core)
    assert np.array_equal(p.scanNum, [[2.0]])
    assert [list(r)[0] for r in p.paramInfo.ravel()] == ["groupName", "saveName", "restrict",
                                                          "numWorkers"]
    f = p.pRFFit
    assert list(f.keys()) == ["rfType", "paramInfo"] + list(G.FIT_PARAM_NAMES[1:])
    assert f.paramInfo.shape == (1, 0)
    assert f.rfType == "gaussian" and f.algorithm == "nelder-mead"
    assert f.timelag == 1 and f.tau == 0.6 and f.exponent == 6
    assert f.amplitudeRatio is None and f.timelag2 is None and f.tau2 is None
    assert f.stimImageDiffTolerance == 5 and not f.crossval and f.applyFiltering == 1
    assert f.dispStimScan == view_get(mini, "curScan")
    # defaultParams with no scanList: every scan of the group
    assert np.array_equal(G.pRFGUI(v=mini, defaultParams=1).scanNum, [[1.0, 2.0]])


def test_rows_as_matlab(mini):
    """The dialog's rows in order, with MATLAB's types and options -- and mrPyTools' numWorkers
    right after restrict, and its own rfTypes 'gaussian-elliptical' and 'divNorm-neural' after
    MATLAB's seven."""
    rows = G.top_params_info(mini) + G.fit_params_info(mini)
    names = [r[0] for r in rows]
    assert names == ["groupName", "saveName", "restrict", "numWorkers"] + list(G.FIT_PARAM_NAMES)
    assert G.PORT_ONLY_ROWS == ("numWorkers",)
    by = {r[0]: r for r in rows}
    assert by["rfType"][1] == G.RF_TYPES and by["algorithm"][1] == G.ALGORITHMS
    assert G.RF_TYPES == ["gaussian", "gaussian-hdr", "gaussian-css", "gaussian-diffs",
                          "gaussian-divs", "gaussian-DoG-CSS", "divNorm", "gaussian-elliptical",
                          "divNorm-neural"]
    assert G.RF_TYPES == G.MATLAB_RF_TYPES + list(G.PORT_ONLY_RF_TYPES)
    assert "type=pushbutton" in by["dispStim"] and "buttonString=Display stimulus" in \
        by["dispStim"] and "passParams=1" in by["dispStim"]
    assert "minmax=[1 2]" in by["dispStimScan"] and "round=1" in by["dispStimScan"]
    assert "contingent=diffOfGamma" in by["tau2"] and "incdec=[-0.1 0.1]" in by["tau2"]
    assert "minmax=[0 100]" in by["stimImageDiffTolerance"]
    assert "type=checkbox" in by["crossval"]
    # without a view: no Display stimulus rows
    assert "dispStim" not in [r[0] for r in G.fit_params_info(None)]


def test_num_workers_row_and_memory(mini, monkeypatch):
    """mrPyTools' numWorkers row (after restrict): 1 to this computer's usable cores, by
    default the preference pRFNumWorkers within them (else all of them), its help naming the
    cores; OK in the dialog keeps the value for the session -- the next dialog shows it --
    without writing the preferences file (MATLAB's); defaultParams (scripts) keeps nothing; the
    read-only display (View/Modify Params) leaves the row out."""
    import os
    from mrpytools.core import cpus, prefs
    monkeypatch.setattr(cpus, "cpu_info", lambda: cpus.CpuInfo(16, 16, 12, 4))
    row = G.top_params_info(mini)[3]
    assert row == G.num_workers_row()
    assert row[:5] == ["numWorkers", 16.0, "minmax=[1 16]", "incdec=[-1 1]", "round=1"]
    assert row[5] == ("Number of processes that fit the voxels at the same time (this computer: "
                      "16 cores (12 performance, 4 efficiency)). Any number gives the same "
                      "results; fewer keep the computer more responsive.")
    prefs.set_pref("pRFNumWorkers", 6.0)
    assert G.num_workers_row()[1] == 6.0
    prefs.set_pref("pRFNumWorkers", 64.0)
    assert G.num_workers_row()[1] == 16.0                    # (within the cores)
    prefs.set_pref("pRFNumWorkers", None)
    shown = []

    def dialog(title, info, defaults=None, **kw):
        shown.append({r[0]: r[1] for r in info})
        return {"numWorkers": 3.0}

    monkeypatch.setattr(mlr.ui, "params_dialog", dialog)
    monkeypatch.setattr(mlr.ui, "select_from_list", lambda title, items, pre=None, **k: [1])
    p = G.pRFGUI(v=mini)
    assert shown[-1]["numWorkers"] == 16.0 and p.numWorkers == 3.0
    assert prefs.get_pref("pRFNumWorkers") == 3.0
    assert not os.path.exists(prefs.defaults_filename())     # (this session only)
    G.pRFGUI(v=mini)
    assert shown[-1]["numWorkers"] == 3.0                    # the next dialog shows it
    prefs.set_pref("pRFNumWorkers", 5.0)
    assert G.pRFGUI(v=mini, defaultParams=1, scanList=[1]).numWorkers == 5.0
    assert prefs.get_pref("pRFNumWorkers") == 5.0 and len(shown) == 2
    assert "numWorkers" in [D._row_name(r) for r in p.paramInfo.ravel()]
    assert "numWorkers" not in [r[0] for r in G.disp_params_info(p)]


def test_restrict_choices(mini):
    """The restrict entries: None, the flat/surface bases, every ROI -- the current ROI on top."""
    assert G.restrict_choices(mini) == ["None"]
    _add_roi(mini, "a", [[1, 1, 1]])
    _add_roi(mini, "b", [[2, 1, 1]])
    view_set(mini, "curROI", 1)
    assert G.restrict_choices(mini) == ["ROI: a", "None", "ROI: b"]


def test_continue_dialog(mini, monkeypatch):
    """With a pRF analysis in the view, 'Continue existing analysis?' asks first; continuing
    returns the old params with the new restrict, mergeAnalysis and the voxels it computed. The
    current analysis is listed whatever its type (MATLAB's putOnTopOfList): continuing a
    non-pRF analysis stops with a message (MATLAB fails later)."""
    params = quick_params(mini, [1])
    D.pRF(mini, params, n_workers=1, save=False)
    asked = []

    def dialog(title, info, defaults=None, **kw):
        asked.append((title, [r[0] for r in info]))
        if title == G.CONTINUE_TITLE:
            assert info[1][1] == ["pRF"]
            return {"continueAnalysis": 1, "continueWhich": "pRF", "restrict": "None"}
        return None

    monkeypatch.setattr(mlr.ui, "params_dialog", dialog)
    p = G.pRFGUI(v=mini)
    assert asked == [(G.CONTINUE_TITLE, ["continueAnalysis", "continueWhich", "restrict"])]
    assert p.mergeAnalysis is True and p.restrict == "None"
    assert np.array_equal(p.computedVoxels[0, 0],
                          view_get(mini, "analysis").d[0, 0].linearCoords)
    assert p.pRFFit.quickPrefit == 1.0
    # a correlation analysis made current: listed, refused
    a = MatStruct(name="corAnal", type="corAnal", groupName="Raw", function="corAnal",
                  reconcileFunction="defaultReconcileParams", mergeFunction="defaultMergeParams",
                  guiFunction="corAnalGUI", params=MatStruct(), overlays=None, curOverlay=0.0,
                  date="")
    view_set(mini, "newAnalysis", a)
    assert G.prf_analyses(mini) == ["corAnal", "pRF"]

    def dialog2(title, info, defaults=None, **kw):
        return {"continueAnalysis": 1, "continueWhich": "corAnal", "restrict": "None"}

    monkeypatch.setattr(mlr.ui, "params_dialog", dialog2)
    warned = []
    monkeypatch.setattr(mlr.ui, "warn", warned.append)
    assert G.pRFGUI(v=mini) is None and "not a pRF analysis" in warned[-1]


def test_fit_params_only_and_display(mini, headless_ui):
    """pRFFitParamsOnly: pRFFit's rows only, returned flat (pRFFit's interrogator); with params:
    the read-only 'pRF parameters' dialog, and None (MATLAB's pRFGUI returns [])."""
    f = G.pRFGUI(v=mini, pRFFitParamsOnly=1)
    assert list(f.keys())[0] == "rfType" and "groupName" not in f and "paramInfo" in f
    p = G.pRFGUI(v=mini, defaultParams=1, scanList=[1])
    rows = G.disp_params_info(p)
    assert [r[0] for r in rows][:3] == ["groupName", "saveName", "restrict"]
    assert rows[0][1] == "Raw" and all(r[-1] == "editable=0" for r in rows)
    names = [r[0] for r in rows]
    assert "dispStim" not in names and "dispHDR" not in names and "paramInfo" not in names
    assert "rfType" in names and "crossval" in names
    assert G.pRFGUI(params=p) is None
    assert headless_ui.calls[-1][1][0] == G.DISPLAY_TITLE


def test_recompute_shows_the_params(mini, headless_ui):
    """Analysis > View/Modify Params & Recompute on a pRF analysis: the parameters shown
    read-only, nothing recomputed (MATLAB evals pRFGUI('params',...), which returns [])."""
    from mrpytools.plugins import pRFv2
    from mrpytools.plugins.registry import recompute_analysis
    pRFv2.register()
    D.pRF(mini, quick_params(mini, [1]), n_workers=1, save=False)
    out = recompute_analysis(mini)
    assert out.result is None and out.analysis_type.name == "pRF"
    assert headless_ui.calls[-1][1][0] == G.DISPLAY_TITLE


def test_hdr_figure():
    """Display HDR: thisGamma on 0:0.1:25 normalised, 'k.-', the parameters in the title (a
    difference of gammas with its second line)."""
    from mrpytools.analysis.prf.hrf import this_gamma
    p = {"timelag": 1, "tau": 0.6, "exponent": 6, "diffOfGamma": 0}
    spec = G.hdr_figure(p)
    tr = spec.panels[0].traces[0]
    t = np.arange(251) / 10
    want = this_gamma(t, 1, 1, 0, 0.6, 6)
    assert np.allclose(tr.x, t) and np.allclose(tr.y, want / want.max())
    assert spec.name == G.HDR_WINDOW and spec.panels[0].xlabel == "Time (sec)"
    assert spec.panels[0].title.startswith("(timelag: ")
    p.update(diffOfGamma=1, amplitudeRatio=0.3, timelag2=2, tau2=1.2, exponent2=6)
    spec = G.hdr_figure(p)
    assert " - " in spec.panels[0].title and "timelag2" in spec.panels[0].title
    want2 = want - this_gamma(t, 0.3, 2, 0, 1.2, 6)
    assert np.allclose(spec.panels[0].traces[0].y, want2 / want2.max())


def test_stimulus_volume(mini, headless_ui, monkeypatch):
    """Display stimulus (the user's request of 2026-12-09): scan dispStimScan's stimulus with
    the dialog's flips, its runs concatenated -- by default as the fit uses them, y up (mlrVol's
    view Axial then shows them as they were presented), with its note --; ``matlab=True``
    flipped in y with MATLAB's message, as pRFGUIDispStimulus does (upside down in mlrVol). The
    dialog's button carries pRFGUI's ``matlab`` (also in pRFFitParamsOnly's dialog) and, pressed,
    shows that volume in mlrVol with imageOrientation 1."""
    from mrpytools.plot import mlrvol as MV
    params = {"dispStimScan": 2, "yFlipStimulus": 0, "xFlipStimulus": 0, "timeShiftStimulus": 0}
    fp = MatStruct(xFlipStimulus=0, yFlipStimulus=0, timeShiftStimulus=0)
    fp.concatInfo = D.first_fit_concat_info(mini, 2, 1)
    stim = S.get_stim(mini, 2, fp)
    said = []
    for matlab, note, want in ((False, G.DISPLAY_STIMULUS_NOTE, stim[0].im),
                               (True, G.MATLAB_FLIP_NOTE, stim[0].im[:, ::-1, :])):
        n = len(headless_ui.messages)
        vol = G.stimulus_volume(mini, params, matlab=matlab)
        said.append([m.strip("\n") for m in headless_ui.messages[n:]])
        assert vol.shape == (192, 108, 168) and np.array_equal(vol, want)
        assert said[-1][-1] == note
    assert not any("Flipping" in m for m in said[0])
    assert said[1][-1] == ("(pRFGUI) Flipping image in y dimension so that appears in mlrVol the "
                           "way it was presented")
    # the button (passParams, callbackArg the view): pressed, the volume in mlrVol
    shown = []
    monkeypatch.setattr(MV, "mlr_vol", lambda im, **k: shown.append((np.array(im), k)))
    for matlab in (False, True):
        rows = G.fit_params_info(mini, matlab=True) if matlab else G.fit_params_info(mini)
        row = [r for r in rows if r[0] == "dispStim"][0]
        callback, arg = row[row.index("callback") + 1], row[row.index("callbackArg") + 1]
        assert arg is mini and callback.keywords == {"matlab": matlab}
        assert callback(arg, params) is None
        want = stim[0].im[:, ::-1, :] if matlab else stim[0].im
        assert np.array_equal(shown[-1][0], want) and shown[-1][1] == {"imageOrientation": 1}
    # pRFGUI's matlab reaches the button, in the main dialog and in pRFFitParamsOnly's
    infos = []

    def dialog(title, info, defaults=None, **kw):
        infos.append(info)
        return None                                          # (cancelled)
    monkeypatch.setattr(mlr.ui, "params_dialog", dialog)
    for matlab in (False, True):
        for fit_only in (0, 1):
            assert G.pRFGUI(v=mini, pRFFitParamsOnly=fit_only, matlab=matlab) is None
            row = [r for r in infos[-1] if r[0] == "dispStim"][0]
            assert row[row.index("callback") + 1].keywords == {"matlab": matlab}


def test_display_stimulus_wedges_on_mlrvol_axial(tmp_path, monkeypatch, headless_ui):
    """Display stimulus on wedges at known polar angles -- 45, 135, -135 and -45 degrees in the
    stimulus' coordinates (x to the right, y up: stim.y rising with the second index, as the
    reader gives it), one per frame --: in mlrVol's view Axial (imageOrientation 1, as the button
    opens it) each wedge is drawn at its own angle on the screen by default; ``matlab=True``,
    MATLAB's second flip in y, draws it at minus its angle (upside down: a clockwise run turns
    counter-clockwise). Synthetic images through the display chain -- independent of tutorial 7's
    check, which reads mglRetinotopy stimfiles."""
    import math
    from _session_factory import make_session
    from mrpytools.plot.figure import panel_ydir
    from mrpytools.plot.mlrvol import mlr_vol
    v = make_session(str(tmp_path / "s"), [np.zeros((2, 2, 1, 6))], junk=0,
                     monkeypatch=monkeypatch)
    xs, ys = np.linspace(-9.75, 9.75, 40), np.linspace(-7.25, 7.25, 30)    # (0.5-deg pixels)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    radius, theta = np.hypot(X, Y), np.degrees(np.arctan2(Y, X))
    angles = [45.0, 135.0, -135.0, -45.0]
    frames = [((np.abs((theta - a + 180) % 360 - 180) <= 15) & (radius >= 1) & (radius <= 7))
              for a in angles]
    stim = [MatStruct(x=X, y=Y, im=np.stack(frames, axis=2).astype(np.float32))]
    model = [math.degrees(math.atan2((f * Y).sum(), (f * X).sum())) for f in frames]
    assert np.allclose(model, angles, atol=0.5)          # (the wedges where they were drawn)
    monkeypatch.setattr(S, "get_stim", lambda v_, scan, fp, **k: stim)
    monkeypatch.setattr(D, "first_fit_concat_info", lambda *a, **k: None)
    for matlab in (False, True):
        display = mlr_vol(G.stimulus_volume(v, {"dispStimScan": 1}, matlab=matlab),
                          imageOrientation=1)
        drawn = []
        for frame in range(1, len(angles) + 1):
            display.set_coordinate(3, frame)
            (axial,) = [p for p in display.spec().panels
                        if p.image is not None and "Axial" in p.title]
            assert (axial.xlabel, axial.ylabel) == ("X", "Y") and panel_ydir(axial) == "reverse"
            img = np.nan_to_num(np.asarray(axial.image.data, dtype=float))
            r, c = np.nonzero(img > img.max() / 2)
            r0, c0 = (img.shape[0] - 1) / 2, (img.shape[1] - 1) / 2
            # (row 1 at the top -- ydir 'reverse' --: up on the screen is the row decreasing)
            drawn.append(math.degrees(math.atan2(-(r.mean() - r0), c.mean() - c0)))
        display.close()
        assert np.allclose(drawn, [-a for a in model] if matlab else model, atol=1.0), matlab


def _where_drawn(panel, values=None):
    """Where ``panel`` draws the largest of its image's ``values`` (default: the image's own),
    as plot/figure.py lays an image out and gui/graphwindow.py draws it -- row r spans 1/n of
    :func:`image_extent`'s y range from its y0 (the first row's edge: ImageItem.setRect), and
    ydir 'reverse' puts the axis' smallest y at the top --: (the row centre's distance from the
    top of the axes as a fraction of their height, the y axis' value there: the tick it sits
    at)."""
    from mrpytools.plot.figure import image_extent, panel_ydir
    data = np.asarray(panel.image.data if values is None else values, dtype=float)
    row = int(np.unravel_index(np.nanargmax(data), data.shape)[0])
    _x0, _x1, y0, y1 = image_extent(panel.image)
    y = y0 + (row + 0.5) * (y1 - y0) / data.shape[0]
    lo, hi = panel.ylim if panel.ylim is not None else (min(y0, y1), max(y0, y1))
    top = (y - lo) / (hi - lo) if panel_ydir(panel) == "reverse" else (hi - y) / (hi - lo)
    return top, y


def _red_added(panel):
    """A stimulus panel's red less its green: the RF pRFPlot adds (0.3 of it) over the stimulus."""
    rgb = np.asarray(panel.image.data, dtype=float)
    return rgb[:, :, 0] - rgb[:, :, 1]


def test_prf_plot_panels_right_side_up():
    """pRFPlot's RF panel and stimulus panels (2026-12-09): an RF in the upper visual field (x 4,
    y 3 degrees) is drawn in the upper half of each panel and at the y axis' positive value --
    its own y: the images unflipped, ydir 'normal' (MATLAB's axis xy) --, also in the panels the
    mouse redraws; ``matlab=True`` draws MATLAB's flipud(rfModel') and flipud(im') in image's axis
    ij: in the upper half as well, but at the axis' negative value (MATLAB's labels upside down:
    the YDir 'reverse' its recorded figure has, tests/test_prf_reference.py). The hline / vline
    at 0 and the limits (the image's extent) are the same either way."""
    from mrpytools.analysis.prf import models as M
    from mrpytools.mlab import mcolon
    from mrpytools.plot import prfplot as PP
    xs, ys = mcolon(-10, 20 / 32, 10).ravel(), mcolon(-6.5, 13 / 20, 6.5).ravel()
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    n = 60
    stim = np.empty((1, 1), dtype=object)
    stim[0, 0] = MatStruct(x=X, y=Y, im=np.zeros(X.shape + (n,)))          # (blank frames)
    ci = MatStruct(n=1.0, whichScan=np.ones((1, n)), whichVolume=np.arange(1, n + 1.0)[None],
                   totalJunkedFrames=0.0, runTransition=np.array([[1.0, n]]))
    d = MatStruct(stimX=X, stimY=Y, stim=stim, concatInfo=ci)
    rf = M.gaussian_rf(X, Y, 4.0, 3.0, 1.0)
    y_peak = float(Y.ravel()[np.argmax(rf)])                 # (the pixel row nearest y = 3)
    assert 2.9 < y_peak < 3.4
    m = MatStruct(tSeries=np.random.default_rng(0).standard_normal(n), modelResponse=np.zeros(n),
                  rfModel=rf, canonical=MatStruct(time=np.arange(10.0), hrf=np.zeros(10)),
                  p=MatStruct(canonical=MatStruct(timelag=1.0, tau=0.6)))
    values = (0.5, float(np.arctan2(3.0, 4.0)), 5.0, 1.0)
    for matlab in (False, True):
        plot = PP.PRFPlot(d, m, (1, 1, 1), values, "gaussian", [0.5], matlab=matlab)
        spec = plot.spec()
        moved = spec.on_move(0, 55.2, float(np.mean(m.tSeries)))
        assert moved is not None and moved.panels[-1].title == "t=55"
        rf_panel = spec.panels[1]
        assert rf_panel.tag == "rf" and rf_panel.ydir == ("reverse" if matlab else "normal")
        np.testing.assert_array_equal(rf_panel.image.data, np.flipud(rf.T) if matlab else rf.T)
        for p, vals in ((rf_panel, None), (spec.panels[-1], _red_added(spec.panels[-1])),
                        (moved.panels[3], _red_added(moved.panels[3]))):
            top, y = _where_drawn(p, vals)
            assert top < 0.5, (matlab, p.tag)                # the upper half: right side up
            assert y == pytest.approx(-y_peak if matlab else y_peak, abs=1e-9), (matlab, p.tag)
            assert p.ydir == ("reverse" if matlab else "normal")
            assert p.hlines[0][0] == 0.0 and np.array_equal(p.traces[0].x, [0.0, 0.0])
            assert tuple(p.traces[0].y) == (ys[0], ys[-1])
            assert (p.image.xdata, p.image.ydata) == ((xs[0], xs[-1]), (ys[0], ys[-1]))
            assert p.xlim is None and p.ylim is None         # (the image's extent: axis tight)
        # the stimulus panels: the RF added in red (0.3) over the grey stimulus (0.7), as MATLAB
        red = _red_added(spec.panels[-1])
        np.testing.assert_allclose(red, 0.3 * (np.flipud(rf.T) if matlab else rf.T), atol=1e-12)


def test_plugin_registrations():
    """plugins/pRFv2.py: Analysis > 'pRF Analysis (v2)' right after Correlation Analysis, the
    interrogators pRFPlot and pRFFit, pRFMergeParams for saveAnalysis' Merge; the help text
    Select Plugins shows."""
    from mrpytools.plugins import pRFv2
    from mrpytools.plugins import registry as R
    pRFv2.register()
    labels = [n.label for n in R.menu_description("/Analysis")]
    assert labels[labels.index("Correlation Analysis") + 1] == "pRF Analysis (v2)"
    assert R.find_interrogator("pRFPlot") is not None
    assert R.find_interrogator("pRFFit") is not None
    assert R.has_function("pRFMergeParams")
    assert R.check_registry() == []
    assert R.available_plugins()["pRFv2"] == "Runs population receptive field analysis."
    at = R.analysis_type("pRF")
    assert at.background and at.gui_function == "pRFGUI" and at.type == "pRFAnal"


def test_prf_plot_figure(mini):
    """pRFPlot on a fitted voxel: the time series with the model, the RF, the canonical HRF and
    five stimulus volumes; the title MATLAB writes; the mouse over the time series moves the
    rectangle and the five volumes."""
    from mrpytools.plot import prfplot as PP
    D.pRF(mini, quick_params(mini, [1]), n_workers=1, save=False)
    d = view_get(mini, "analysis").d[0, 0]
    spec = PP.prf_plot(mini, 1, 1, 2, 1, 1, [], show=False)
    assert spec.nrows == 5 and spec.ncols == 5 and len(spec.panels) == 8
    ts = spec.panels[0]
    assert ts.xlabel == "Time (volumes)" and ts.ylabel == "BOLD (%)"
    assert ts.title.startswith("[2 1 1] r^2=") and " gaussian [x=" in ts.title
    assert len(ts.traces[1].y) == 168 and ts.traces[0].style == "fill"
    assert np.allclose(ts.traces[0].x[:2], [46, 50])
    assert [p.title for p in spec.panels[3:]] == ["t=46", "t=47", "t=48", "t=49", "t=50"]
    rf = spec.panels[1]
    assert rf.image is not None and rf.image.data.shape == (108, 192)
    assert rf.ydir == "normal" and all(p.ydir == "normal" for p in spec.panels[3:])
    assert spec.panels[2].title.startswith("lag: 1.00 tau: 0.60")
    new = spec.on_move(0, 80.2, float(np.mean(ts.traces[1].y)))
    assert new is not None and [p.title for p in new.panels[3:]][-1] == "t=80"
    assert new.panels[1] is spec.panels[1]                # the RF panel is not redrawn
    assert spec.on_move(1, 80, 0) is None
    # MATLAB's axis tight, once at t = 50: the axis does not follow the rectangle, and the mouse
    # is followed only inside it
    n = len(ts.traces[1].y)
    assert ts.xlim == (1.0, float(max(n, 50))) and new.panels[0].xlim == ts.xlim
    lo, hi = np.nanmin(ts.traces[1].y), np.nanmax(ts.traces[1].y)
    assert ts.ylim == (lo, hi) and new.panels[0].ylim == ts.ylim
    moved = new.on_move(0, 3.0, float(np.mean(ts.traces[1].y)))
    assert moved.panels[0].xlim == ts.xlim and np.allclose(moved.panels[0].traces[0].x[:2],
                                                            [-1, 3])
    assert moved.on_move(0, 0.4, float(lo)) is None                 # (round(x) = 0 < 1)
    assert moved.on_move(0, n + 0.6, float(lo)) is None
    assert moved.on_move(0, 20.0, float(hi) + 1.0) is None
    k = list(d.linearCoords.ravel()).index(2.0)
    r_text = ts.title.split("\n")[1]
    assert r_text == " ".join("%0.2f" % x for x in d.r[k])


def test_prf_plot_unfitted_voxel(mini, monkeypatch):
    """A voxel the analysis did not fit: pRFFit's interrogator fits it and the four overlays get
    its values there (overlayDataReplace) -- the same fit as pRFFit's interrogator form gives --,
    every other voxel unchanged; no figure."""
    from mrpytools.analysis.prf.fit import pRFFit
    from mrpytools.plot import prfplot as PP
    _add_roi(mini, "one", [[1, 1, 1]])
    params = quick_params(mini, [1])
    params.restrict = "ROI: one"
    D.pRF(mini, params, n_workers=1, save=False)
    before = [np.array(view_get(mini, "overlayData", 1, k)) for k in (1, 2, 3, 4)]
    assert np.isnan(before[0][2, 1, 1])
    out = PP.prf_plot(mini, 1, 1, 3, 2, 2, [], show=False)
    assert out is None
    after = [np.array(view_get(mini, "overlayData", 1, k)) for k in (1, 2, 3, 4)]
    fit = pRFFit(mini, 1, 1, 3, 2, 2, [], fitTypeParams=view_get(mini, "analysis").params.pRFFit)
    want = [fit.r2, fit.polarAngle, fit.eccentricity, fit.std]
    for b, a, w in zip(before, after, want):
        assert np.array_equal(a[2, 1, 1], float(np.ravel(w)[0]), equal_nan=True)
        mask = np.ones(a.shape, bool)
        mask[2, 1, 1] = False
        assert np.array_equal(a[mask], b[mask], equal_nan=True)
    assert np.isfinite(after[1][2, 1, 1])                # (a fit was made: its polar angle)


def test_prf_plot_roi_figure(mini):
    """pRFPlotROI for a ROI: RF coverage, centres, eccentricity against rfHalfWidth (gaussian:
    one row of three panels)."""
    from mrpytools.plot import prfplot as PP
    _add_roi(mini, "all", [[x, y, z] for x in (1, 2, 3) for y in (1, 2) for z in (1, 2)])
    D.pRF(mini, quick_params(mini, [1]), n_workers=1, save=False)
    a = view_get(mini, "analysis")
    d = a.d[0, 0]
    data = [view_get(mini, "overlayData", 1, k) for k in (1, 2, 3, 4)]
    roi = [view_get(mini, "roi", 1)]
    spec = PP.prf_plot_roi_spec(mini, roi, d, a, data[0], data[2], data[1], data[3], 0.0)
    assert spec.name == PP.ROI_WINDOW and spec.nrows == 1 and spec.ncols == 3
    assert spec.panels[0].title == "all rf (r2 cutoff: 0.00)"
    assert spec.panels[1].title == "all centers"
    n_good = int(np.sum(data[0] > 0))
    assert len(spec.panels[0].traces) == n_good
    # hline(0) / vline(0): dotted black; axis square: the stimulus' limits, no locked units
    # (the third panel's limits, when a voxel lies within 6 degrees, are equal: there axis square
    # is axis equal; without one MATLAB sets neither)
    for p in spec.panels[:2]:
        assert p.hlines == [(0.0, (0.0, 0.0, 0.0), ":")] and p.vlines == p.hlines
        assert not p.equal and p.xlim == (d.stimX.min(), d.stimX.max())
    third = spec.panels[2]
    assert (third.equal and third.xlim == third.ylim) if third.xlim is not None else \
        not third.equal


def test_plot_mean():
    """jgMatlab's plotmean: an arrow at nanmean from 2/20 to 5/20 of the height below the top,
    the mean's text centred 1/20 below the top with two decimals more than its leading zeros."""
    from mrpytools.plot import prfplot as PP
    traces, texts = PP.plot_mean([0.05, 0.07, np.nan], (0.0, 1.0), (0.0, 20.0))
    assert texts[0].text == "0.0600" and texts[0].halign == "center"
    assert texts[0].x == pytest.approx(0.06) and texts[0].y == 19.0
    stem, head = traces
    assert np.allclose(stem.x, 0.06) and stem.y[0] == 18.0
    assert head.style == "fill" and head.y.min() == 15.0          # (the tip at 5/20)
    assert PP.plot_mean([12.345], (0, 1), (0, 1))[1][0].text == "12.35"
    assert PP.plot_mean([-0.5, -0.3], (0, 1), (0, 1))[1][0].text == "-0.40"
    assert PP.plot_mean([], (0, 1), (0, 1)) == ([], [])


def test_display_stimulus_read_only(mini, headless_ui, prf_session_dir):
    """Display stimulus in a window opened read-only, with saveStimImage (and
    recomputeStimImage) ticked: the save is refused before the stimulus is drawn; the stimulus
    is shown all the same and the stimfile is not touched."""
    import os
    import types
    from mrpytools.core.view import view_get as vg
    path = vg(mini, "stimFileName", 1)[0]
    assert os.path.realpath(path).startswith(os.path.realpath(str(vg(mini, "homeDir"))))
    with open(path, "rb") as f:
        before = f.read()
    headless_ui.window = types.SimpleNamespace(read_only=True)
    vol = G.stimulus_volume(mini, {"dispStimScan": 1, "saveStimImage": 1,
                                   "recomputeStimImage": 1, "verbose": 0})
    assert vol.shape == (192, 108, 168)
    assert S.READ_ONLY_SAVE_MESSAGE in headless_ui.warnings
    with open(path, "rb") as f:
        assert f.read() == before
